"""zhiyue.chen 前端 (llama2.py / llm_read.py) 的 host 侧单元测试 — 无需板卡与模型.

覆盖:
- AWQ GEMM -> 硬件 MatMul_NT 布局转换器 (llama2.convert_*):
  手算用例 + 与 operators.dequant_w4 的语义 round-trip + 与 iq_map 登记的
  shape/nbytes 逐项对账 (前端 <-> 登记表 <-> numpy 参考三方契约)
- LlmRead: 合成 mini safetensors (2 分片 + config.json + 干扰文件) 的
  分片索引 / 键查找 / KeyError / config 装载
- Llama2 静态接口: wkey / w4_keys / w4_addrs 顺序 / weight_keys 全量计数 /
  weight_type_of 分类 / _text_rotary_cos_sin (默认 rope_theta 与 [cos,cos] 拼接)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test"))

import iq_map                                    # noqa: E402
from operators import dequant_w4, pack_uint4, unpack_uint4  # noqa: E402
from llama2 import (                             # noqa: E402
    Llama2,
    WeightType,
    _pack_u4_pairs,
    _unpack_awq_i32,
    convert_qweight,
    convert_qzeros,
    convert_scales,
    weight_type_of,
)
from llm_read import LlmRead as LlmReadCls       # noqa: E402

HIDDEN, FFN, GROUP = iq_map.HIDDEN, iq_map.FFN, iq_map.GROUP


# ---------------------------------------------------------------------------
# AWQ -> NT 转换器
# ---------------------------------------------------------------------------

def test_unpack_awq_i32_hand():
    """int32 0x12345678 低位 nibble 在前 -> [8,7,6,5,4,3,2,1]."""
    out = _unpack_awq_i32(np.array([[0x12345678]], dtype=np.int32))
    assert out.shape == (1, 8)
    assert out.tolist() == [[8, 7, 6, 5, 4, 3, 2, 1]]


def test_pack_u4_pairs_matches_operators():
    """llama2._pack_u4_pairs 与 operators.pack_uint4 是同一约定 (偶低奇高)."""
    rng = np.random.default_rng(0)
    q = rng.integers(0, 16, size=(5, 12)).astype(np.uint8)
    assert np.array_equal(_pack_u4_pairs(q), pack_uint4(q))
    # 手算: [1,2] -> 0x21, [3,4] -> 0x43
    assert _pack_u4_pairs(np.array([[1, 2, 3, 4]], dtype=np.uint8)).tolist() \
        == [[0x21, 0x43]]


def _awq_reference_weight(qweight, qzeros, scales):
    """直接按 AWQ GEMM 存储语义反量化 (不经 llama2 转换器), 作为独立参考."""
    K, N = qweight.shape[0], _unpack_awq_i32(qweight).shape[1]
    G = qzeros.shape[0]
    q_kn = _unpack_awq_i32(qweight).astype(np.float32)   # (K, N)
    z_gn = _unpack_awq_i32(qzeros).astype(np.float32)    # (G, N)
    w = np.empty((N, K), dtype=np.float32)
    for g in range(G):
        q_g = q_kn[g * 128:(g + 1) * 128, :].T           # (N, 128)
        z_g = z_gn[g, :][:, None]                        # (N, 1)
        s_g = scales[g, :].astype(np.float32)[:, None]   # (N, 1)
        w[:, g * 128:(g + 1) * 128] = (q_g - z_g) * s_g
    return w


def test_convert_roundtrip_vs_dequant():
    """随机 AWQ 布局 -> llama2 转换器 -> operators.dequant_w4,
    结果必须与独立参考逐元素一致 (转换器搬运的是语义, 不是字节)."""
    rng = np.random.default_rng(42)
    N, K = 8, 256                      # G = K/128 = 2
    qweight = rng.integers(0, 1 << 31, size=(K, N // 8), dtype=np.int32)
    qzeros = rng.integers(0, 1 << 31, size=(K // GROUP, N // 8), dtype=np.int32)
    scales = (rng.standard_normal((K // GROUP, N)) * 0.02).astype(np.float16)

    w_q = unpack_uint4(convert_qweight(qweight), K)      # (N, K) uint8
    z_q = unpack_uint4(convert_qzeros(qzeros), K // GROUP)  # (N, G) uint8
    s_q = convert_scales(scales)                          # (N, G) f16

    assert w_q.shape == (N, K) and z_q.shape == (N, K // GROUP)
    assert s_q.shape == (N, K // GROUP) and s_q.dtype == np.float16

    w = dequant_w4(w_q, s_q, z_q)
    ref = _awq_reference_weight(qweight, qzeros, scales)
    assert np.array_equal(w, ref)


@pytest.mark.parametrize("case,N,K", [
    ("matmul_w4_qkvo", HIDDEN, HIDDEN),
    ("matmul_w4_gate_up", FFN, HIDDEN),
    ("matmul_w4_down", HIDDEN, FFN),
])
def test_convert_nbytes_matches_iq_map(case, N, K):
    """转换后的权重字节布局必须与 iq_map 登记的 in1/in2/in3 完全对账."""
    spec = iq_map.by_case(case, "prefill")
    qw = convert_qweight(np.zeros((K, N // 8), np.int32))
    qz = convert_qzeros(np.zeros((K // GROUP, N // 8), np.int32))
    sc = convert_scales(np.zeros((K // GROUP, N), np.float16))

    # 字节数对账
    assert qw.nbytes == spec.inputs[1].nbytes, f"{case} qweight"
    assert sc.nbytes == spec.inputs[2].nbytes, f"{case} scales"
    assert qz.nbytes == spec.inputs[3].nbytes, f"{case} qzeros"
    # 逻辑 shape 对账 (uint4 以 1B/元素逻辑视图登记)
    assert unpack_uint4(qw, K).shape == spec.inputs[1].shape
    assert unpack_uint4(qz, K // GROUP).shape == spec.inputs[3].shape
    assert sc.shape == spec.inputs[2].shape


# ---------------------------------------------------------------------------
# LlmRead: 合成 mini checkpoint
# ---------------------------------------------------------------------------

@pytest.fixture()
def mini_ckpt(tmp_path):
    import safetensors.numpy as st
    d1 = {"model.layers.0.input_layernorm.weight": np.arange(8, dtype=np.float16),
          "model.layers.0.self_attn.q_proj.qweight":
              np.arange(4, dtype=np.int32) * 0x01010101}
    d2 = {"lm_head.weight": np.ones((3, 4), dtype=np.float16)}
    st.save_file(d1, str(tmp_path / "model-00001-of-00002.safetensors"))
    st.save_file(d2, str(tmp_path / "model-00002-of-00002.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(
        {"rope_theta": 10000.0, "num_hidden_layers": 32}))
    (tmp_path / "notes.txt").write_text("不是 safetensors, 应被忽略")
    return tmp_path


def test_llm_read_shard_index_and_read(mini_ckpt):
    r = LlmReadCls(str(mini_ckpt))
    assert len(r.key_files) == 3
    assert set(r.key_files) == {
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.self_attn.q_proj.qweight",
        "lm_head.weight"}
    np.testing.assert_array_equal(
        r.read("lm_head.weight"), np.ones((3, 4), dtype=np.float16))
    np.testing.assert_array_equal(
        r.read("model.layers.0.self_attn.q_proj.qweight"),
        np.arange(4, dtype=np.int32) * 0x01010101)


def test_llm_read_missing_key(mini_ckpt):
    r = LlmReadCls(str(mini_ckpt))
    with pytest.raises(KeyError, match="not found"):
        r.read("model.layers.99.mlp.down_proj.qweight")


def test_llm_read_config(mini_ckpt):
    r = LlmReadCls(str(mini_ckpt))
    assert r.config["rope_theta"] == 10000.0
    assert r.config["num_hidden_layers"] == 32


def test_llm_read_no_config(tmp_path):
    import safetensors.numpy as st
    st.save_file({"a": np.zeros(2, np.float16)}, str(tmp_path / "x.safetensors"))
    assert LlmReadCls(str(tmp_path)).config == {}


# ---------------------------------------------------------------------------
# Llama2 静态接口 (无需实例化板卡)
# ---------------------------------------------------------------------------

def _bare_llama2():
    """绕过 __init__ (会开板卡), 只挂静态方法需要的字段."""
    obj = Llama2.__new__(Llama2)
    obj.num_layers = 32
    return obj


def test_weight_keys_full_inventory():
    keys = _bare_llama2().weight_keys()
    # 每层: 2 norm + 7 proj × 3 件套 = 23, 32 层 + final_norm + lm_head
    assert len(keys) == 32 * 23 + 2 == 738
    assert keys[0] == "model.layers.0.input_layernorm.weight"
    assert "model.layers.0.self_attn.q_proj.qweight" in keys
    assert keys[-2:] == ["model.norm.weight", "lm_head.weight"]
    assert len(set(keys)) == len(keys), "key 重复"


def test_w4_keys_order():
    assert Llama2.w4_keys("q_proj", 3) == [
        "model.layers.3.self_attn.q_proj.qweight",
        "model.layers.3.self_attn.q_proj.qzeros",
        "model.layers.3.self_attn.q_proj.scales"]
    assert Llama2.w4_keys("down_proj", 0) == [
        "model.layers.0.mlp.down_proj.qweight",
        "model.layers.0.mlp.down_proj.qzeros",
        "model.layers.0.mlp.down_proj.scales"]


def test_w4_addrs_order_matches_spec():
    """w4_addrs 顺序 (qweight, scales, qzeros) 必须与 matmul_w4 登记的
    in1=w_q, in2=scale, in3=zp 一致 (注意与 w4_keys 的 qz/sc 顺序不同)."""
    obj = _bare_llama2()
    obj.addr_of = lambda key: key        # 桩: 直接回 key 看顺序
    got = obj.w4_addrs("v_proj", 5)
    assert got == ["model.layers.5.self_attn.v_proj.qweight",
                   "model.layers.5.self_attn.v_proj.scales",
                   "model.layers.5.self_attn.v_proj.qzeros"]
    spec = iq_map.by_case("matmul_w4_qkvo", "prefill")
    assert [t.slot for t in spec.inputs] == ["in0", "in1", "in2", "in3"]


def test_weight_type_of():
    assert weight_type_of("model.layers.0.self_attn.q_proj.qweight") is WeightType.QWEIGHT
    assert weight_type_of("model.layers.0.self_attn.q_proj.qzeros") is WeightType.QZEROS
    assert weight_type_of("model.layers.0.self_attn.q_proj.scales") is WeightType.SCALES
    assert weight_type_of("model.embed_tokens.weight") is WeightType.EMBED
    assert weight_type_of("lm_head.weight") is WeightType.LM_HEAD
    assert weight_type_of("model.norm.weight") is WeightType.NORM


def test_rotary_cos_sin_default_theta():
    obj = Llama2.__new__(Llama2)
    obj.llm_config, obj.head_dim, obj.seq_length = {}, 128, 256
    cos, sin = obj._text_rotary_cos_sin()
    assert cos.shape == sin.shape == (256, 1, 128)
    assert cos.dtype == sin.dtype == np.float16
    # [cos, cos] 拼接: 前后两半相同
    assert np.array_equal(cos[..., :64], cos[..., 64:])
    assert np.array_equal(sin[..., :64], sin[..., 64:])
    # position 0 频率全 1
    assert np.all(cos[0, 0, :64] == np.float16(1.0))
    # config 的 rope_theta 优先生效 (1e6 与默认 1e4 结果不同)
    obj.llm_config = {"rope_theta": 1.0e6}
    cos2, _ = obj._text_rotary_cos_sin()
    assert not np.array_equal(cos, cos2)
