#!/usr/bin/env python3
"""zhiyue.chen 前端 (llama2.Llama2) + 周炜智驱动 (u280.U280) 真机装载冒烟测试.

合成一份全尺寸 Llama2-7B AWQ 形状的假 checkpoint (9 分片, 每张量恒定字节图案),
走 Llama2.__init__ -> init_module 全流程: U280 真实后端 init + load_all_iq +
738 个权重键读取 + AWQ->NT 重打包 + 逐张量 H2C DMA + KV cache/embed/cos/sin 分配,
再抽样 C2H 读回比对字节图案. 不执行任何算子 IQ —— 算子 IQ 未交付, 数值端到端
联调等交付后进行; 本测试验证的是前端 <-> 驱动 <-> HBM 的装载通路.

用法 (zwz 服务器):
    python3 test/frontend_load_smoke.py gen    # 合成 checkpoint (~3.7GB, 免 root)
    sudo env PYTHONPATH=/home/zwz/.local/lib/python3.8/site-packages \\
        python3 test/frontend_load_smoke.py run   # 板上装载 + 读回 (需 root)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent.parent))   # test/ -> 仓库根

HIDDEN, FFN, VOCAB, LAYERS, GROUP = 4096, 11008, 32000, 32, 128
# 写死路径: run 阶段以 root 运行, Path.home() 会变成 /root
CKPT = Path(os.environ.get("FAKE_CKPT", "/home/zwz/fake_ckpt_llama2_awq"))
SHARDS = 9

# proj 名 -> (N, K) 与 self_attn/mlp 归属 (与 llama2.LAYER_WEIGHTS 一致)
PROJS = {
    "q_proj": (HIDDEN, HIDDEN, "self_attn"),
    "k_proj": (HIDDEN, HIDDEN, "self_attn"),
    "v_proj": (HIDDEN, HIDDEN, "self_attn"),
    "o_proj": (HIDDEN, HIDDEN, "self_attn"),
    "gate_proj": (FFN, HIDDEN, "mlp"),
    "up_proj": (FFN, HIDDEN, "mlp"),
    "down_proj": (HIDDEN, FFN, "mlp"),
}


def iter_tensors():
    """(key, shape, dtype, pattern_byte) 的规范顺序; gen 与 run 共用,
    保证装载后的读回期望与生成时逐字节一致."""
    idx = 0
    for i in range(LAYERS):
        yield (f"model.layers.{i}.input_layernorm.weight",
               (HIDDEN,), np.float16, idx & 0xFF); idx += 1
        for name, (N, K, where) in PROJS.items():
            base = f"model.layers.{i}.{where}.{name}"
            yield (base + ".qweight", (K, N // 8), np.int32, idx & 0xFF); idx += 1
            yield (base + ".qzeros", (K // GROUP, N // 8), np.int32, idx & 0xFF); idx += 1
            yield (base + ".scales", (K // GROUP, N), np.float16, idx & 0xFF); idx += 1
        yield (f"model.layers.{i}.post_attention_layernorm.weight",
               (HIDDEN,), np.float16, idx & 0xFF); idx += 1
    yield ("model.embed_tokens.weight", (VOCAB, HIDDEN), np.float16, idx & 0xFF); idx += 1
    yield ("model.norm.weight", (HIDDEN,), np.float16, idx & 0xFF); idx += 1
    yield ("lm_head.weight", (VOCAB, HIDDEN), np.float16, idx & 0xFF); idx += 1


def _pattern_arr(shape, dtype, byte):
    a = np.empty(shape, dtype=dtype)
    a.view(np.uint8)[:] = byte
    return a


def gen():
    import safetensors.numpy as st
    if CKPT.is_dir() and any(CKPT.glob("*.safetensors")):
        print(f"[GEN] {CKPT} 已存在, 跳过合成")
        return
    CKPT.mkdir(parents=True)
    (CKPT / "config.json").write_text(json.dumps({
        "num_hidden_layers": LAYERS, "hidden_size": HIDDEN,
        "num_attention_heads": 32, "rope_theta": 10000.0}))
    all_t = list(iter_tensors())
    per = (len(all_t) + SHARDS - 1) // SHARDS
    total = 0
    t0 = time.time()
    for s in range(SHARDS):
        chunk = all_t[s * per:(s + 1) * per]
        if not chunk:
            break
        d = {k: _pattern_arr(shape, dtype, byte)
             for k, shape, dtype, byte in chunk}
        st.save_file(d, str(CKPT / f"model-{s + 1:05d}-of-{SHARDS:05d}.safetensors"))
        total += sum(a.nbytes for a in d.values())
        print(f"[GEN] shard {s + 1}/{SHARDS}: {len(d)} tensors, "
              f"累计 {total / 1e9:.2f} GB")
    print(f"[GEN] 完成: {len(all_t)} tensors, {total / 1e9:.2f} GB, "
          f"{time.time() - t0:.0f}s -> {CKPT}")


def run():
    from llama2 import Llama2, _CONVERTERS, weight_type_of
    from u280 import HBM_SIZE_BYTES

    t0 = time.time()
    llama2 = Llama2(str(CKPT))
    print(f"[RUN] U280 init_device + load_all_iq OK ({time.time() - t0:.1f}s)")

    t1 = time.time()
    llama2.init_module()
    dt = time.time() - t1
    total = sum(s.nbytes for s in llama2.key_specs.values())
    hi = max(s.addr + s.nbytes for s in llama2.key_specs.values())
    print(f"[RUN] load_weights: {len(llama2.key_specs)} tensors, "
          f"{total / 1e9:.2f} GB DMA {dt:.0f}s ({total / dt / 1e9:.2f} GB/s)")
    print(f"[RUN] 权重区最高字节 0x{hi:x} ({hi / 1e9:.2f} GB) < HBM "
          f"{HBM_SIZE_BYTES / 1e9:.0f} GB: {'OK' if hi < HBM_SIZE_BYTES else 'OVERFLOW'}")
    assert hi < HBM_SIZE_BYTES

    kv_end = max(llama2.k_cache_addr[-1], llama2.v_cache_addr[-1]) \
        + 256 * HIDDEN * 2
    print(f"[RUN] KV cache 区末尾 0x{kv_end:x} ({kv_end / 1e9:.2f} GB)")
    assert kv_end < HBM_SIZE_BYTES

    # 抽样 C2H 读回: 首块 / +4K / 尾块 (全部 4K 对齐), 与转换后期望字节比对
    info = {k: (shape, dtype, byte) for k, shape, dtype, byte in iter_tensors()}
    checks = ["model.layers.0.self_attn.q_proj.qweight",
              "model.layers.0.self_attn.q_proj.qzeros",
              "model.layers.31.mlp.down_proj.scales",
              "model.layers.15.mlp.gate_proj.qweight",
              "lm_head.weight"]
    for key in checks:
        shape, dtype, byte = info[key]
        arr = _pattern_arr(shape, dtype, byte)
        conv = _CONVERTERS.get(weight_type_of(key))
        if conv is not None:
            arr = conv(arr)
        expect = arr.tobytes()
        spec = llama2.key_specs[key]
        for off in (0, 4096, spec.nbytes - 4096):
            got = llama2.u280.c2h(spec.addr + off, 4096)
            assert got == expect[off:off + 4096], \
                f"{key}@+0x{off:x} 读回与期望不符"
        print(f"[RUN] readback OK: {key} ({spec.nbytes} B @ 0x{spec.addr:x})")

    print("=" * 50)
    print("FRONTEND LOAD SMOKE PASS "
          "(装载通路 OK; 算子 IQ 未交付, 数值端到端待 IQ 交付后联调)")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("gen", "run"):
        raise SystemExit(__doc__)
    (gen if sys.argv[1] == "gen" else run)()
