"""Llama2-7B w4f16 算子 numpy 参考实现.

对照算子需求表,为每个算子提供 host 侧参考模型,
用于生成 golden 数据与 RTL 预验证比对(交付物 #7: golden + 可复现脚本).

数值约定:
- 接口 dtype 与需求表一致: 激活 f16, 权重 uint4(以 uint8 数组承载, 取值 0..15),
  scale f16, zero-point uint4, 索引 int32; LM head 输出 f32.
- 内部统一用 f32 累加/计算, 输出时舍入回接口 dtype (模拟硬件 f16 写回 HBM).
- w4 反量化遵循 AWQ 配置 (group=128, zero_point=true):
  非对称 dequant  w = (q - z) * s, 沿 K 维每 group_size 个元素一组.

注意: 需求表 Prefill/Decode 中 down-proj 的 scale/zp 曾写作 1x4096x84 (笔误,
128*84=10752 != 11008), 已更正为 1x4096x86 (K=11008、group=128 时组数
11008/128=86; 见 docs/operator_requirements.md §6 更正说明).
此处按 K // group_size 推导组数, 即 86.
"""

from __future__ import annotations

import zlib

import numpy as np

F16 = np.float16
F32 = np.float32


def _f32(x: np.ndarray) -> np.ndarray:
    return x.astype(F32)

# 随机数生成与张量初始化


def _seed(name: str) -> int:
    """由用例名派生稳定 seed, 与执行顺序无关."""
    return zlib.crc32(name.encode("utf-8"))


def _rng(name: str) -> np.random.Generator:
    return np.random.default_rng(_seed(name))


def rf16(rng, shape, scale=0.02):
    """小幅值 f16 随机张量 (接近真实激活/权重分布, 避免 f16 溢出)."""
    return (rng.standard_normal(shape) * scale).astype(F16)


# ---------------------------------------------------------------------------
# 基础算子
# ---------------------------------------------------------------------------

def add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Add: 逐元素加, 支持广播 (需求表两处: c 维广播 maskAdd 与同形残差 Add)."""
    return (_f32(a) + _f32(b)).astype(F16)


def mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Mul: 逐元素乘, 支持广播 (拼接算子中的 -1 维 / 1 维广播均由此覆盖)."""
    return (_f32(a) * _f32(b)).astype(F16)


def silu(x: np.ndarray) -> np.ndarray:
    """SiLU: x * sigmoid(x)."""
    xf = _f32(x)
    return (xf / (1.0 + np.exp(-xf))).astype(F16)


def softmax_f16(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax_f16: axis=-1, max 减法保证数值稳定."""
    xf = _f32(x)
    xf = xf - xf.max(axis=axis, keepdims=True)
    e = np.exp(xf)
    return (e / e.sum(axis=axis, keepdims=True)).astype(F16)


def gather(x: np.ndarray, indices: np.ndarray, axis: int = 0) -> np.ndarray:
    """Gather: axis=0 按索引取行 (Cos/Sin 表与 embedding 查表)."""
    return np.take(x, indices.astype(np.int64), axis=axis)


# ---------------------------------------------------------------------------
# 拼接算子: RMSNorm = ReduceMean(x^2)+eps -> Rsqrt -> Mul -> Mul(weight)
# ---------------------------------------------------------------------------

def reduce_mean_square(x: np.ndarray, eps: float = 1.0e-5) -> np.ndarray:
    """ReduceMean(x^2): 沿最后一维求均方, +eps, keepdims."""
    xf = _f32(x)
    return (np.mean(xf * xf, axis=-1, keepdims=True) + eps).astype(F16)


def rsqrt(x: np.ndarray) -> np.ndarray:
    """Rsqrt: 1/sqrt(x)."""
    return (1.0 / np.sqrt(_f32(x))).astype(F16)


def rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = 1.0e-5) -> np.ndarray:
    """RMSNorm: x * rsqrt(mean(x^2)+eps) * weight, eps=1.0e-5.

    严格按需求表第 5 节的拼接顺序组合子算子, 与硬件逐拍写回 f16 的行为对齐.
    """
    ms = reduce_mean_square(x, eps)
    r = rsqrt(ms)
    return mul(mul(x, r), weight)


# ---------------------------------------------------------------------------
# 拼接算子: Rope = X*Cos + RotateHalf(X)*Sin
# ---------------------------------------------------------------------------

def rotate_half(x: np.ndarray) -> np.ndarray:
    """RotateHalf: cat(-x[..., D/2:], x[..., :D/2], axis=-1)."""
    d = x.shape[-1] // 2
    return np.concatenate([-_f32(x[..., d:]), _f32(x[..., :d])], axis=-1).astype(F16)


def rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Rope: Y = X*Cos + RotateHalf(X)*Sin, cos/sin 沿 head 维广播."""
    return add(mul(x, cos), mul(rotate_half(x), sin))


# ---------------------------------------------------------------------------
# MatMul 族
# ---------------------------------------------------------------------------

def dequant_w4(w_q: np.ndarray, scale: np.ndarray, zp: np.ndarray,
               group_size: int = 128) -> np.ndarray:
    """w4 反量化: w = (q - z) * s, 沿 K 维分组.

    w_q:   (N, K) uint8, 取值 0..15 (逻辑 uint4)
    scale: (N, G) f16,  G = K // group_size
    zp:    (N, G) uint8, 取值 0..15
    返回:  (N, K) f32
    """
    n, k = w_q.shape
    if k % group_size != 0:
        raise ValueError(f"K={k} 不能被 group_size={group_size} 整除")
    g = k // group_size
    if scale.shape != (n, g) or zp.shape != (n, g):
        raise ValueError(
            f"scale/zp 形状应为 ({n}, {g}), 实际 {scale.shape}/{zp.shape}")
    qg = w_q.reshape(n, g, group_size).astype(F32)
    sg = _f32(scale).reshape(n, g, 1)
    zg = zp.reshape(n, g, 1).astype(F32)
    return ((qg - zg) * sg).reshape(n, k)


def matmul_nt_w4f16(x: np.ndarray, w_q: np.ndarray, scale: np.ndarray,
                    zp: np.ndarray, group_size: int = 128) -> np.ndarray:
    """MatMul_NT_w4f16: out = x @ dequant(w4)^T.

    x: (B, S, K) f16; w_q: (N, K) uint4; scale/zp: (N, K//group_size)
    out: (B, S, N) f16 (f32 累加后舍入).
    """
    w = dequant_w4(w_q, scale, zp, group_size)
    return (_f32(x) @ w.T).astype(F16)


def matmul_nt_f16(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """MatMul_NT_f16 (LM head): out = x @ w^T, 输出 f32.

    x: (..., K) f16; w: (N, K) f16; out: (..., N) f32.
    """
    return _f32(x) @ _f32(w).T


def matmul_f16_qk(q: np.ndarray, k: np.ndarray) -> np.ndarray:
    """MatMul_f16 (QK^T): 逐 head 计算 q @ k^T.

    q: (B, Sq, H, D) f16; k: (B, Sk, H, D) f16 -> out: (B, H, Sq, Sk) f16.
    对应需求表 prefill (1x256x32x128)^2 -> 1x32x256x256 及 decode 对应行.
    """
    qh = _f32(q).transpose(0, 2, 1, 3)  # (B, H, Sq, D)
    kh = _f32(k).transpose(0, 2, 1, 3)  # (B, H, Sk, D)
    return (qh @ kh.transpose(0, 1, 3, 2)).astype(F16)


def matmul_f16_xv(scores: np.ndarray, v: np.ndarray) -> np.ndarray:
    """MatMul_f16 (Attention×V): 逐 head 计算 scores @ v.

    scores: (B, H, Sq, Sk) f16; v: (B, Sk, H, D) f16 -> out: (B, Sq, H, D) f16.
    对应需求表 prefill 1x32x256x256 × 1x256x32x128 -> 1x256x32x128 及 decode 对应行.
    """
    vh = _f32(v).transpose(0, 2, 1, 3)  # (B, H, Sk, D)
    o = _f32(scores) @ vh               # (B, H, Sq, D)
    return o.transpose(0, 2, 1, 3).astype(F16)


# ---------------------------------------------------------------------------
# uint4 打包辅助 (对接 hex 文件/DMA 布局)
# ---------------------------------------------------------------------------

def pack_uint4(q: np.ndarray) -> np.ndarray:
    """将取值 0..15 的 uint8 数组两两打包: 偶数下标放低 nibble, 奇数放高 nibble."""
    q = np.asarray(q, dtype=np.uint8)
    if q.shape[-1] % 2 != 0:
        raise ValueError("打包维度长度必须为偶数")
    lo = q[..., 0::2]
    hi = q[..., 1::2]
    return lo | (hi << 4)


def unpack_uint4(packed: np.ndarray, last_dim: int) -> np.ndarray:
    """pack_uint4 的逆操作, last_dim 为解包后最后一维长度."""
    lo = packed & 0x0F
    hi = packed >> 4
    out = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.uint8)
    out[..., 0::2] = lo
    out[..., 1::2] = hi
    return out[..., :last_dim]
