#!/usr/bin/env python3
"""run_decode.py — Llama-2-7B-AWQ U280 板上 decode 统一入口 (2026-11-12).

拿到 llama2_release 包的任何人用这一个脚本即可跑通:
  加载模型 -> lean 注册 13 个板上 runner -> lmhead W 256MB 预上传
  -> host prefill -> 板上 decode 逐 token 生成 (greedy).

路径全部相对本文件 (包内自包含); 模型路径可用 --model 覆盖.

用法:
  python3 run_decode.py                                # prompt "Hello", 2 token
  python3 run_decode.py --prompt "The capital of France is" --max-tokens 8
  python3 run_decode.py --model /path/to/Llama-2-7B-AWQ

环境开关 (默认快档, 已在 import 前设好, 可用环境变量覆盖):
  LLAMA2_IQ_BATCH=1      B1 链 ioctl 推 IQ 指令流 (需 2026-11-11 修复版驱动)
  LLAMA2_TB_SETTLE=1e-4  cfg_rst 后 settle 快档 (校验读回仍 fail-fast)

参考: _decode_full_timing.py (同逻辑的逐 token 计时版, 2026-11-12 ×2 验证).
"""
import argparse
import os
import sys
import time
from pathlib import Path

# 快档默认 — 必须在 import u280/board_runners 之前设 (模块级读环境变量)
os.environ.setdefault("LLAMA2_IQ_BATCH", "1")
os.environ.setdefault("LLAMA2_TB_SETTLE", "1e-4")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "test"))

from llama2_hybrid import Llama2Hybrid, RUNNERS  # noqa: E402
from u280 import U280  # noqa: E402
import board_runners  # noqa: E402
from board_runners import (RsqrtRunner, MulDecodeRunner, LmheadRunner,  # noqa: E402
                           RotateRunner, MatmulW4Runner, ReduceMeanRunner,
                           AddDecodeRunner, _MUL_DECODE_CASES,
                           _MM_DECODE_CASES, _install_fast_packer)
import iq_map  # noqa: E402

IQ = HERE / "IQ"


def main():
    ap = argparse.ArgumentParser(
        description="Llama-2-7B-AWQ U280 板上 decode (混合运行时)")
    ap.add_argument("--model", default="/home/zwz/models/Llama-2-7B-AWQ",
                    help="模型目录 (Llama-2-7B-AWQ)")
    ap.add_argument("--prompt", default="Hello")
    ap.add_argument("--max-tokens", type=int, default=2)
    args = ap.parse_args()

    t00 = time.time()
    llama2 = Llama2Hybrid(args.model, dry_run=False)
    print(f"[e2e] model load: {time.time() - t00:.1f}s", flush=True)

    u = U280(backend="xdma", timeout_s=30.0, poll_s=0.0005, csr_settle_s=0)
    u.init_device()
    u.reset_smi()

    # ---- lean 注册 (13 runner; 同 _decode_full_timing.py) ----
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

    # lmhead reload_rounds: lean 集内 W 低区 clobber 上界 (同 register_all 尾段)
    lmh = runners[("common", "lmhead_matmul_nt_f16")]
    w_top = lmh.tl.W_BASE + LmheadRunner.ROUNDS * lmh.tl.W_ROUND_STRIDE
    hi = 0
    for r in runners.values():
        if r is not lmh:
            hi = max(hi, board_runners._w_clobber_hi(r))
    hi = min(hi, w_top)
    if hi > lmh.tl.W_BASE:
        lmh.reload_rounds = -(-(hi - lmh.tl.W_BASE) // lmh.tl.W_ROUND_STRIDE)
    print(f"[e2e] lmhead reload_rounds={lmh.reload_rounds}", flush=True)

    # lmhead W 256MB 预上传
    t0 = time.time()
    lmh.upload_weights(llama2.lm_head)
    print(f"[e2e] lmhead W upload: {time.time() - t0:.1f}s", flush=True)

    # 每 layer 进度打印 (decode only)
    _fw = Llama2Hybrid._forward_layer

    def fw(self, i, phase, x, mask, pos):
        t0 = time.time()
        out = _fw(self, i, phase, x, mask, pos)
        if phase == "decode":
            print(f"  [layer {i:2d}] {time.time() - t0:6.1f}s", flush=True)
        return out

    Llama2Hybrid._forward_layer = fw

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok.encode(args.prompt)
    print(f"[e2e] prompt={args.prompt!r} -> {len(ids)} tokens", flush=True)

    t0 = time.time()
    token = llama2.run_prefill(ids)
    print(f"[e2e] prefill: {time.time() - t0:.1f}s -> first token {token} "
          f"({tok.decode([token])!r})", flush=True)
    text = tok.decode([token])

    times = []
    for i in range(args.max_tokens):
        t1 = time.time()
        nxt = llama2.run_decode(token)
        dt = time.time() - t1
        times.append(dt)
        text += tok.decode([nxt])
        print(f"[decode] token {i + 1}: {dt:.1f}s -> {nxt} "
              f"({tok.decode([nxt])!r})", flush=True)
        token = nxt

    if times:
        avg = sum(times) / len(times)
        print(f"[decode] {len(times)} token 平均 {avg:.1f}s "
              f"({avg / 60:.1f}min/token)", flush=True)
    print(f"[e2e] generated: {text!r}", flush=True)
    u.close()
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
