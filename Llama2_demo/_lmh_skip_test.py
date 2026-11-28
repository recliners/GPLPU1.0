#!/usr/bin/env python3
# _lmh_skip_test.py — lmhead W 复验跳过 ×2 验收 (2026-11-26)
# run1: 指纹口径迁移 (源权重 crc + layout 版本) 后首轮 = 全量上传重写状态
# run2: 复验跳过, 期望 ~0.5s (源 crc ~0.4s + 16 点稀疏 c2h)
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("LLAMA2_F2_NROWS", "1")
sys.path.insert(0, "/home/zwz/llama2_demo")
sys.path.insert(0, "/home/zwz/llama2_demo/test")

from u280 import U280  # noqa: E402
from board_runners import LmheadRunner  # noqa: E402

u = U280(backend="xdma", timeout_s=30.0, poll_s=0.0005, csr_settle_s=0)
u.init_device()
u.reset_smi()

t0 = time.time()
from llama2_hybrid import Llama2Hybrid  # noqa: E402
l2 = Llama2Hybrid("/home/zwz/models/Llama-2-7B-AWQ", dry_run=False)
print(f"[lmh-skip-test] model load: {time.time() - t0:.1f}s", flush=True)

lmh = LmheadRunner(u, Path("/home/zwz/llama2_demo/IQ/lmhead_matmul_nt_f16"))
for i in (1, 2):
    lmh.w_ready = False
    t0 = time.time()
    lmh.upload_weights(l2.lm_head)
    print(f"[lmh-skip-test] run{i}: {time.time() - t0:.1f}s", flush=True)
u.close()
print("[done]", flush=True)
