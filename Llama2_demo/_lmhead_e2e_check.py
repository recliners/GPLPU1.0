#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""_lmhead_e2e_check.py — 全板 e2e: 板 decode + 板 lmhead, 逐 token 对拍 (2026-11-22).

背景: 11-22 判别实验发现 lmhead 累加残留已消失 (x=0 -> 0 非零列,
HBM 全搜无巨值模式)。本脚本 = _decode_full_timing.py 全结构 +:

  1. 强制板 lmhead (脚本头弹掉 LLAMA2_LMHEAD_HOST, 不走 host 兜底);
  2. _final_token monkey-patch: 板 logits + host f32 ref 同步算,
     逐 token 打印 max|diff|/坏列数/argmax 对比 (残留若复生立即可见);
  3. 结尾 x=0 ×2 探针: e2e 的 4 次 lmhead launch 后残留是否被重新引入。

预期 (11-21 host 兜底 run 的参考序列): prefill 'Hello' -> 29892 (',')
-> 306 ('I') -> 626 ('am') -> ...

用法 (生产档已是库默认, 2026-11-26 起; 命令行无需 env):
    python3 _lmhead_e2e_check.py            # 常驻路径深度验收
(LLAMA2_DECODE_TOKENS=N 改生成数; V4 镜像路径对照回归:
 LLAMA2_W4_RESIDENT=0 python3 _lmhead_e2e_check.py  ← 11-26 起必须
 显式 =0, env -u 不再有效 (默认开); LLAMA2_LMHEAD_FLUSH=1 已退役,
 lmhead v2 自清后无需冲刷, 代码保留备查)
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

# 必须在 import llama2_hybrid 前: _LMHEAD_HOST 在 import 时读环境
os.environ.pop("LLAMA2_LMHEAD_HOST", None)

sys.path.insert(0, "/home/zwz/llama2_demo")
sys.path.insert(0, "/home/zwz/llama2_demo/test")

t00 = time.time()
from llama2_hybrid import Llama2Hybrid, RUNNERS, HIDDEN
from u280 import U280
import board_runners
from board_runners import (RsqrtRunner, MulDecodeRunner, LmheadRunner,
                           RotateRunner, MatmulW4Runner, ReduceMeanRunner,
                           AddDecodeRunner, PrefillMatmulW4Runner,
                           _MUL_DECODE_CASES, _MM_DECODE_CASES,
                           _install_fast_packer, _launch_case_tb)
import iq_map
import test_u280_lmhead_board as tl

IQ = Path("/home/zwz/llama2_demo/IQ")
model_path = "/home/zwz/models/Llama-2-7B-AWQ"

llama2 = Llama2Hybrid(model_path, dry_run=False)
print(f"[e2e] model load: {time.time() - t00:.1f}s", flush=True)

u = U280(backend="xdma", timeout_s=30.0, poll_s=0.0005, csr_settle_s=0)
u.init_device()
u.reset_smi()

runners = RUNNERS
runners[("decode", "rsqrt")] = RsqrtRunner(u, IQ / "decode_rsqrt", 1)
for case in _MUL_DECODE_CASES:
    spec = iq_map.by_case(case, "decode")
    runners[("decode", case)] = MulDecodeRunner(
        u, IQ / f"decode_{case}", f"decode_{case}", spec.outputs[0].shape)
runners[("common", "lmhead_matmul_nt_f16")] = LmheadRunner(
    u, IQ / "lmhead_matmul_nt_f16")
runners[("decode", "rotate_half")] = RotateRunner(
    u, IQ / "decode_rotate_half", 2, 4096)
for case, (d, K, nkb, S) in _MM_DECODE_CASES.items():
    spec = iq_map.by_case(case, "decode")
    runners[("decode", case)] = MatmulW4Runner(
        u, IQ / d, K, nkb, S, spec.outputs[0].shape[-1])
runners[("decode", "reduce_mean_square")] = ReduceMeanRunner(
    u, IQ / "reduce_mean_lcs_fpga_decode", 1)
runners[("decode", "add_f16")] = AddDecodeRunner(u, IQ / "decode_add_residual")
runners[("decode", "add_mask")] = AddDecodeRunner(u, IQ / "decode_add_mask")
print(f"[e2e] lean register: {len(runners)} runners", flush=True)
_install_fast_packer(u)

lmh = runners[("common", "lmhead_matmul_nt_f16")]
t0 = time.time()
lmh.upload_weights(llama2.lm_head)
print(f"[e2e] lmhead W upload: {time.time() - t0:.1f}s", flush=True)

# W4 decode 三镜像全常驻上传 (LLAMA2_W4_RESIDENT, 11-26 起默认开,
# =0 关): 一次性 5.02GB (~70s, v3 避界布局); 上传后
# runner._resident_uploaded 置位, decode w4 走常驻分支 —— 每 token
# 镜像 pack (~69s) 与 h2c (~11s) 全消。
if os.environ.get("LLAMA2_W4_RESIDENT", "1") != "0":
    t0 = time.time()
    board_runners.upload_w4_resident(
        u, llama2.w4,
        {k: runners[("decode", f"matmul_w4_{k}")]
         for k in ("qkvo", "gate_up", "down")})
    print(f"[e2e] w4 resident upload: {time.time() - t0:.1f}s", flush=True)

# host ref 用与板同一 ftz 语义 (x/W 都过 ftz_f16 再升 f32)
_LMH_F32 = np.ascontiguousarray(
    tl.ftz_f16(np.ascontiguousarray(llama2.lm_head, dtype="<f2")),
    dtype=np.float32)


def host_ref(last):
    xv = tl.ftz_f16(np.ascontiguousarray(last, dtype="<f2").reshape(-1))
    return xv.astype(np.float32) @ _LMH_F32.T


# ------------- lmhead 前冲刷 (LLAMA2_LMHEAD_FLUSH=1) -------------
# 状态机定案 (2026-11-22): 写入方 = decode reduce_mean_square (引擎内部
# 垃圾, 328 列确定性); 冲刷方 = prefill_matmul_nt_w4f16_qkvo_m16 2 tile
# (~15s)。每次 lmhead launch 前冲一次 = 残留不出场, argmax 可信。
# 布局核查: pf_mm 只写 [0,2MB)/0x10000000/0x20000000/0x30000000 各 2MB/
# st0 [0x40000000,+32KB)/out 0x70000000 —— 与 lmhead W 常驻区
# [0x40400000,+256MB) 零重叠, x/out 区 lmhead 每 launch 重写, 安全。
FLUSH = bool(os.environ.get("LLAMA2_LMHEAD_FLUSH"))
_pfm = None
_frng = np.random.default_rng(20261122)
_flush_in = (
    (_frng.standard_normal((1, 256, 4096)) * 0.02).astype("<f2"),
    _frng.integers(0, 256, (4096, 2048), dtype=np.uint8),
    (_frng.standard_normal((4096, 32)) * 0.01).astype("<f2"),
    _frng.integers(0, 256, (4096, 16), dtype=np.uint8),
)


def lmhead_flush():
    global _pfm
    if _pfm is None:
        _pfm = PrefillMatmulW4Runner(
            u, IQ / "prefill_matmul_nt_w4f16_qkvo_m16", 4096, 128,
            0x40000, 4096)
    x, qw, sc, qz = _flush_in
    _pfm.run(x, qw, sc, qz, max_tiles=2)


# ---------------- _final_token 对拍 patch ----------------
_ft_orig = Llama2Hybrid._final_token
LOGITS = {"board": [], "ref": []}


def _ft(self, phase, x, last_row):
    norm = self._rmsnorm(phase, x, self.final_norm)
    last = norm[:, last_row:last_row + 1, :].reshape(1, HIDDEN)
    if FLUSH:
        tf = time.time()
        lmhead_flush()
        print(f"  [flush {phase}] pf_mm 2 tile 冲刷 {time.time() - tf:.1f}s",
              flush=True)
    logits = self._op("common", "lmhead_matmul_nt_f16", last,
                      self.lm_head).reshape(-1)
    ref = host_ref(last).reshape(-1)
    diff = np.abs(logits - ref)
    nbad = int((diff > 1e-2).sum())
    am_b, am_r = int(np.argmax(logits)), int(np.argmax(ref))
    print(f"  [lmhead {phase}] max|diff| {diff.max():.3e} | >1e-2 列 {nbad} | "
          f"argmax 板 {am_b} vs ref {am_r} {'一致' if am_b == am_r else '不一致!'}",
          flush=True)
    LOGITS["board"].append(logits.copy())
    LOGITS["ref"].append(ref.copy())
    self.last_logits = logits
    return am_b


Llama2Hybrid._final_token = _ft

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(model_path)
prompt = "Hello"
ids = tok.encode(prompt)
print(f"[e2e] prompt={prompt!r} -> {len(ids)} tokens", flush=True)

t0 = time.time()
token = llama2.run_prefill(ids)
print(f"[e2e] prefill: {time.time() - t0:.1f}s -> first token {token} "
      f"({tok.decode([token])!r})", flush=True)

n_tok = int(os.environ.get("LLAMA2_DECODE_TOKENS", "3"))
for i in range(n_tok):
    t1 = time.time()
    nxt = llama2.run_decode(token)
    print(f"[decode] token {i + 1}: {time.time() - t1:.1f}s -> {nxt} "
          f"({tok.decode([nxt])!r})", flush=True)
    token = nxt

# ---------------- 结尾 x=0 残留探针 ×2 ----------------
print("\n[end-state] x=0 残留复测", flush=True)


def x0_run():
    xv = tl.ftz_f16(np.zeros(4096, dtype="<f2"))
    lo, img = tl.x_image(xv)
    u.h2c(img, lo, len(img))
    _launch_case_tb(u, lmh.handle, tile_rst=False)
    out, _ = tl.read_out(u, 500)
    out = out.astype(np.float32).reshape(-1)
    return np.nonzero(np.abs(out) > 1e-3)[0]


nz1 = x0_run()
nz2 = x0_run()
print(f"[end-state] x=0 非零列: 第1次 {len(nz1)}, 第2次 {len(nz2)}"
      f"{'  —— 残留未复生' if len(nz1) == 0 and len(nz2) == 0 else '  —— 残留复生!'}",
      flush=True)

np.savez("/tmp/lmh_e2e.npz",
         board=np.array(LOGITS["board"]), ref=np.array(LOGITS["ref"]))
print(f"\n[总耗时 {time.time() - t00:.0f}s] saved /tmp/lmh_e2e.npz", flush=True)
u.close()
print("[done]", flush=True)
