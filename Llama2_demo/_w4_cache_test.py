#!/usr/bin/env python3
# _w4_cache_test.py — W4 常驻复验跳过/镜像缓存路径验收 (2026-11-26)
#
# 用法 (服务器):
#   python3 _w4_cache_test.py full   # 建缓存+全量上传 (需模型装载, ~2.5min)
#   python3 _w4_cache_test.py skip   # 复验跳过路径 (不需模型, 秒级)
#
# full 模式: 装载 w4, 走 pack+上传+落盘 (或缓存命中时读盘上传)。
# skip 模式: w4=None 调用 —— 只有复验通过才能置位, 验证三级路径 1。
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("LLAMA2_F2_NROWS", "1")
os.environ.setdefault("LLAMA2_W4_RESIDENT", "1")

sys.path.insert(0, "/home/zwz/llama2_demo")
sys.path.insert(0, "/home/zwz/llama2_demo/test")

import numpy as np  # noqa: E402,F401
from u280 import U280  # noqa: E402
import board_runners  # noqa: E402
import iq_map  # noqa: E402
from board_runners import (MatmulW4Runner, _MM_DECODE_CASES,  # noqa: E402
                           _install_fast_packer)

IQ = Path("/home/zwz/llama2_demo/IQ")
mode = sys.argv[1] if len(sys.argv) > 1 else "skip"

u = U280(backend="xdma", timeout_s=30.0, poll_s=0.0005, csr_settle_s=0)
u.init_device()
u.reset_smi()

runners = {}
for case, (d, K, nkb, S) in _MM_DECODE_CASES.items():
    spec = iq_map.by_case(case, "decode")
    short = case.replace("matmul_w4_", "")          # qkvo / gate_up / down
    runners[short] = MatmulW4Runner(
        u, IQ / d, K, nkb, S, spec.outputs[0].shape[-1])
_install_fast_packer(u)

w4 = None
if mode == "full":
    from llama2_hybrid import Llama2Hybrid
    t0 = time.time()
    llama2 = Llama2Hybrid("/home/zwz/models/Llama-2-7B-AWQ", dry_run=False)
    print(f"[cache-test] model load: {time.time() - t0:.1f}s", flush=True)
    w4 = llama2.w4

t0 = time.time()
board_runners.upload_w4_resident(u, w4, runners)
print(f"[cache-test] upload_w4_resident({mode}): "
      f"{time.time() - t0:.1f}s", flush=True)
print("[cache-test] flags:",
      {k: r._resident_uploaded for k, r in runners.items()}, flush=True)
u.close()
print("[done]", flush=True)
