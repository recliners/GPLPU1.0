#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""_gen_demo.py — 自定义输入生成演示 (2026-11-26).

纯生成: 自定义 prompt, 板上全链 (W4 常驻 + 板 lmhead), 打印完整生成文本。
无对拍/无探针 (深度验收用 _lmhead_e2e_check.py)。

用法:
  python3 _gen_demo.py "Once upon a time" 8
  (生产档开关已在脚本头部 setdefault, 无需命令行 env; 参数 [prompt]
   [生成token数], 默认 "Hello" 8; 亦可 LLAMA2_PROMPT 环境变量)
"""
import os
import sys
import time
from pathlib import Path

os.environ.pop("LLAMA2_LMHEAD_HOST", None)   # lmhead 强制走板
# 生产档默认 (2026-11-26 起库默认即以下值, 此块为自文档+旧库保险;
# 显式 env 仍可覆盖, 如 LLAMA2_W4_RESIDENT=0 走镜像; 路径对照回归
# 请用 _lmhead_e2e_check.py)
os.environ.setdefault("LLAMA2_IQ_BATCH", "1")       # B1 指令链
os.environ.setdefault("LLAMA2_TB_SETTLE", "1e-4")   # 快 settle
os.environ.setdefault("LLAMA2_F2_NROWS", "1")       # F2 N-rows
os.environ.setdefault("LLAMA2_W4_RESIDENT", "1")    # W4 常驻
os.environ.setdefault("LLAMA2_NO_AUTO_RESET", "1")  # 出错保现场

sys.path.insert(0, "/home/zwz/llama2_demo")
sys.path.insert(0, "/home/zwz/llama2_demo/test")

t00 = time.time()
from llama2_hybrid import Llama2Hybrid, RUNNERS            # noqa: E402
from u280 import U280                                      # noqa: E402
import board_runners                                       # noqa: E402
from board_runners import (RsqrtRunner, MulDecodeRunner, LmheadRunner,  # noqa: E402
                           RotateRunner, MatmulW4Runner, ReduceMeanRunner,
                           AddDecodeRunner, _MUL_DECODE_CASES,
                           _MM_DECODE_CASES, _install_fast_packer)
import iq_map                                              # noqa: E402

IQ = Path("/home/zwz/llama2_demo/IQ")
model_path = "/home/zwz/models/Llama-2-7B-AWQ"
prompt = (sys.argv[1] if len(sys.argv) > 1
          else os.environ.get("LLAMA2_PROMPT", "Hello"))
n_tok = (int(sys.argv[2]) if len(sys.argv) > 2
         else int(os.environ.get("LLAMA2_DECODE_TOKENS", "8")))

llama2 = Llama2Hybrid(model_path, dry_run=False)
print(f"[gen] model load: {time.time() - t00:.1f}s", flush=True)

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
print(f"[gen] lean register: {len(runners)} runners", flush=True)
_install_fast_packer(u)

lmh = runners[("common", "lmhead_matmul_nt_f16")]
t0 = time.time()
lmh.upload_weights(llama2.lm_head)
print(f"[gen] lmhead W upload: {time.time() - t0:.1f}s", flush=True)

if os.environ.get("LLAMA2_W4_RESIDENT", "1") != "0":
    t0 = time.time()
    board_runners.upload_w4_resident(
        u, llama2.w4,
        {k: runners[("decode", f"matmul_w4_{k}")]
         for k in ("qkvo", "gate_up", "down")})
    print(f"[gen] w4 resident upload: {time.time() - t0:.1f}s", flush=True)

from transformers import AutoTokenizer                     # noqa: E402
tok = AutoTokenizer.from_pretrained(model_path)
ids = tok.encode(prompt)
print(f"[gen] prompt={prompt!r} -> {len(ids)} tokens", flush=True)

gen = []
t0 = time.time()
token = llama2.run_prefill(ids)
gen.append(token)
print(f"[gen] prefill: {time.time() - t0:.1f}s", flush=True)

for i in range(n_tok):
    t1 = time.time()
    token = llama2.run_decode(token)
    gen.append(token)
    print(f"[gen] decode {i + 1}/{n_tok}: {time.time() - t1:.1f}s", flush=True)

print("\n========== 生成结果 ==========", flush=True)
print(f"[prompt] {prompt}", flush=True)
print(f"[output] {tok.decode(gen)}", flush=True)
print(f"[token ids] {gen}", flush=True)
print(f"[总耗时 {time.time() - t00:.0f}s]", flush=True)
u.close()
print("[done]", flush=True)
