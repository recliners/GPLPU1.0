"""全部已登记 IQ 的测试套件 (单文件: golden 数据生成 + 上板流程 + pytest 入口).

覆盖 iq_map 全部登记项 (示例条目 prefill/sample 除外, 见 _IGNORE):

- 输入生成: shape/dtype 取自 iq_map 登记表 (常量固化原则, 测试不自带维度);
  seed 名/分布/取数顺序与 golden 文件 ``cases/*.npz`` 逐条一致, 保证
  上板数据 = RTL 预验证 golden 的同一份随机数据。漂移防护:
  test_golden_matches_npz 对 cases/*.npz 做逐字节比对。
- 上板流程: H2C 写各输入 (in_i → U280.in_addrs[i]) → adjust_addr() 把真实
  HBM 基址写进 IQ → execute() 提交并等 DONE → C2H 读回 out0 → 与期望输出
  按数值比对 (绝对容差 ±0.01, 按 16B 行汇报), 全对打印 CASE PASS。
  IQ 未交付 (iqfile 未填写/文件缺失) 的条目自动 CASE SKIP, 不算失败。

通过标准: 仅当输出与参考逐元素误差均不超过 ±0.01 才 CASE PASS;
DONE=1 / 中断 / RTL_VERSION 正确均不构成通过证据。

UNVERIFIED: R1 — IQ 内 HBM 基址装载时改写 (U280.adjust_addr) 依赖 R1 spike。
UNVERIFIED: Q-W4 — w4 权重/zp 按逻辑视图 (uint8 承载, 1B/元素) 发送;
物理打包布局未定 (glossary Q-W4), 规范落地后需改为打包字节流。

命令行:
  python3 test/test_iq_board.py                     # 全部用例上板流程
  python3 test/test_iq_board.py prefill             # 只跑某 phase
  python3 test/test_iq_board.py prefill reduce_mean_square
  python3 test/test_iq_board.py --host              # 只做 golden 自检
  python3 test/test_iq_board.py --list              # 列出全部用例
pytest (无需板卡):
  pytest test/test_iq_board.py -v
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

# 仓库无包结构: 按文件位置把仓库根与 test/ 补进模块搜索路径
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "test")]

import iq_map               # noqa: E402  IQ 登记表: shape/dtype 唯一来源
import operators as op      # noqa: E402  numpy 参考实现
from u280 import U280       # noqa: E402  板卡驱动接口

# True = 用非默认地址测试 U280.adjust_addr 的地址改写逻辑 (依赖 R1, 见 iq_map);
# False = 使用 u280.in_addrs/out_addrs 的默认 HBM 基址, 不改写 IQ。
_TEST_ADDR = True

# 示例条目, 非真实算子 (需求表无对应行), 不进套件
_IGNORE = {("prefill", "sample")}

CASES: list[iq_map.IQSpec] = [
    s for s in iq_map.IQ_MAP if (s.phase, s.case) not in _IGNORE]

_NP_DTYPE = {iq_map.F16: np.float16, iq_map.F32: np.float32,
             iq_map.U4: np.uint8, iq_map.U8: np.uint8, iq_map.I32: np.int32}

# golden npz 目录 (gitignored; test_golden_matches_npz 据此做交叉比对)
_NPZ_DIR = ROOT / "cases"


# ---------------------------------------------------------------------------
# 输入生成辅助 — seed/分布/取数顺序与 cases/*.npz golden 一致 (漂移由 npz 交叉比对兜底)
# ---------------------------------------------------------------------------

def _rng(name: str) -> np.random.Generator:
    return op._rng(name)


def _rq4(rng: np.random.Generator, shape: tuple) -> np.ndarray:
    """逻辑 uint4 (uint8 承载, 取值 0..15); 同 golden 用例."""
    return rng.integers(0, 16, size=shape).astype(np.uint8)


def _causal_mask(shape: tuple, real_len: int | None = None) -> np.ndarray:
    """maskAdd 用因果掩码: 允许位置 0, 屏蔽位置 -3e4; 同 golden 用例."""
    mask = np.full(shape, -3.0e4, dtype=np.float16)
    sq, sk = shape[-2], shape[-1]
    t = sk if real_len is None else real_len
    allowed = np.arange(sk) <= (np.arange(sq)[:, None] + (t - sq))
    mask[..., allowed] = np.float16(0.0)
    return mask


# 生成函数签名: (spec, seed_name) -> ({"in0": arr, ...}, out0_arr); 取数顺序
# 必须与 golden 用例逐次一致 (同一 rng 顺序流, 否则 npz 交叉比对失败)。

def gen_reduce_mean_square(spec, name):
    x = op.rf16(_rng(name), spec.inputs[0].shape)
    return {"in0": x}, op.reduce_mean_square(x, iq_map.EPS)


def gen_rsqrt(spec, name):
    # 正值输入, 模拟 ms+eps 的实际分布; 同 golden 用例。
    # in1 是固定 OEM 常量 (iq_map.RSQRT_MAGIC_LUT, R3), 不占 rng 取数顺序。
    x = _rng(name).uniform(
        0.5, 2.0, size=spec.inputs[0].shape).astype(np.float16)
    magic = np.frombuffer(iq_map.RSQRT_MAGIC_LUT, dtype=np.uint8)
    return {"in0": x, "in1": magic}, op.rsqrt(x)


def gen_bcast_mul(b_scale: float):
    def f(spec, name):
        rng = _rng(name)
        a = op.rf16(rng, spec.inputs[0].shape)
        b = op.rf16(rng, spec.inputs[1].shape, b_scale)
        return {"in0": a, "in1": b}, op.mul(a, b)
    return f


def gen_w4(spec, name):
    """MatMul_NT_w4f16: n/k 从权重登记 shape 反推, 适配 qkvo/gate_up/down."""
    rng = _rng(name)
    x = op.rf16(rng, spec.inputs[0].shape)
    n, k = spec.inputs[1].shape
    w_q = _rq4(rng, (n, k))
    scale = op.rf16(rng, (n, k // iq_map.GROUP), 0.01)
    zp = _rq4(rng, (n, k // iq_map.GROUP))
    return ({"in0": x, "in1": w_q, "in2": scale, "in3": zp},
            op.matmul_nt_w4f16(x, w_q, scale, zp))


def gen_rotate_half(spec, name):
    x = op.rf16(_rng(name), spec.inputs[0].shape)
    return {"in0": x}, op.rotate_half(x)


def gen_qk(spec, name):
    rng = _rng(name)
    q = op.rf16(rng, spec.inputs[0].shape)
    k = op.rf16(rng, spec.inputs[1].shape)
    return {"in0": q, "in1": k}, op.matmul_f16_qk(q, k)


def gen_add_mask(real_len):
    def f(spec, name):
        scores = op.rf16(_rng(name), spec.inputs[0].shape, 4.0)
        mask = _causal_mask(spec.inputs[1].shape, real_len)
        return {"in0": scores, "in1": mask}, op.add(scores, mask)
    return f


def gen_softmax(spec, name):
    x = op.rf16(_rng(name), spec.inputs[0].shape, 4.0)
    return {"in0": x}, op.softmax_f16(x)


def gen_xv(spec, name):
    rng = _rng(name)
    scores = op.rf16(rng, spec.inputs[0].shape)
    v = op.rf16(rng, spec.inputs[1].shape)
    return {"in0": scores, "in1": v}, op.matmul_f16_xv(scores, v)


def gen_ew(fn):
    """同形逐元素二元算子 (add_f16=Add / mul_gate=Mul 共用分布与取数顺序)."""
    def f(spec, name):
        rng = _rng(name)
        a = op.rf16(rng, spec.inputs[0].shape)
        b = op.rf16(rng, spec.inputs[1].shape)
        return {"in0": a, "in1": b}, fn(a, b)
    return f


def gen_silu(spec, name):
    x = op.rf16(_rng(name), spec.inputs[0].shape)
    return {"in0": x}, op.silu(x)


def gen_lmhead(spec, name):
    """LM head: 输出 f32。w 为 32000x4096 f16 (~250MB), 生成峰值内存 ~2GB。"""
    rng = _rng(name)
    x = op.rf16(rng, spec.inputs[0].shape)
    w = op.rf16(rng, spec.inputs[1].shape)
    return {"in0": x, "in1": w}, op.matmul_nt_f16(x, w)


# (phase, case) -> (golden seed 名, 生成函数); seed 名 = cases/*.npz 文件名。
# 注意两处命名差异: iq_map 的 matmul_xv ↔ golden *_matmul_av,
# add_f16 ↔ golden *_add_residual。
RECIPES: dict[tuple[str, str], tuple[str, object]] = {}
for _ph in ("prefill", "decode"):
    RECIPES[_ph, "reduce_mean_square"] = (f"{_ph}_reduce_mean_square",
                                          gen_reduce_mean_square)
    RECIPES[_ph, "rsqrt"] = (f"{_ph}_rsqrt", gen_rsqrt)
    RECIPES[_ph, "rmsnorm_mul_rsqrt"] = (f"{_ph}_rmsnorm_mul_rsqrt",
                                         gen_bcast_mul(1.0))
    RECIPES[_ph, "rmsnorm_mul_weight"] = (f"{_ph}_rmsnorm_mul_weight",
                                          gen_bcast_mul(1.0))
    RECIPES[_ph, "matmul_w4_qkvo"] = (f"{_ph}_matmul_w4_qkvo", gen_w4)
    RECIPES[_ph, "rotate_half"] = (f"{_ph}_rotate_half", gen_rotate_half)
    RECIPES[_ph, "rope_mul_cos"] = (f"{_ph}_rope_mul_cos", gen_bcast_mul(1.0))
    RECIPES[_ph, "matmul_qk"] = (f"{_ph}_matmul_qk", gen_qk)
    RECIPES[_ph, "add_mask"] = (f"{_ph}_add_mask",
                                gen_add_mask(None if _ph == "prefill" else 137))
    RECIPES[_ph, "softmax"] = (f"{_ph}_softmax", gen_softmax)
    RECIPES[_ph, "matmul_xv"] = (f"{_ph}_matmul_av", gen_xv)
    RECIPES[_ph, "add_f16"] = (f"{_ph}_add_residual", gen_ew(op.add))
    RECIPES[_ph, "matmul_w4_gate_up"] = (f"{_ph}_matmul_w4_gate_up", gen_w4)
    RECIPES[_ph, "silu"] = (f"{_ph}_silu", gen_silu)
    RECIPES[_ph, "mul_gate"] = (f"{_ph}_mul_gate", gen_ew(op.mul))
    RECIPES[_ph, "matmul_w4_down"] = (f"{_ph}_matmul_w4_down", gen_w4)
RECIPES["common", "lmhead_matmul_nt_f16"] = (
    "lmhead_matmul_nt_f16", gen_lmhead)


# ---------------------------------------------------------------------------
# 校验与比对
# ---------------------------------------------------------------------------

def make_golden(spec: iq_map.IQSpec) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """生成一条用例的输入与期望输出, 并逐槽位校验 shape/dtype 等于登记项."""
    name, gen = RECIPES[(spec.phase, spec.case)]
    inputs, ref = gen(spec, name)
    problems: list[str] = []
    for t in (*spec.inputs, *spec.outputs):
        arr = inputs.get(t.slot, ref if t.slot == "out0" else None)
        if arr is None:
            problems.append(f"{t.slot}: 生成函数未产出")
        elif arr.shape != t.shape:
            problems.append(f"{t.slot}: shape {arr.shape} != 登记 {t.shape}")
        elif arr.dtype != _NP_DTYPE[t.dtype]:
            problems.append(f"{t.slot}: dtype {arr.dtype} != 登记 {t.dtype}")
    if problems:
        raise AssertionError(
            f"{spec.phase}/{spec.case}: 生成数据与登记项不符:\n  "
            + "\n  ".join(problems))
    return inputs, ref


TOL = 0.01  # 数值容差: |板上 - 参考| <= TOL 视为一致 (按元素)


def diff_16b(got: bytes, want: bytes, dtype: np.dtype = np.float16,
             tol: float = TOL) -> list[str]:
    """按数值比对 (绝对容差 tol), 失配以 16B 行为单位汇报 (空 = 全部在容差内)."""
    if len(got) != len(want):
        return [f"长度不一致: 板上 {len(got)} B, 参考 {len(want)} B"]
    dtype = np.dtype(dtype)
    g = np.frombuffer(got, dtype=dtype).astype(np.float32)
    w = np.frombuffer(want, dtype=dtype).astype(np.float32)
    # 用 <= 取反而非 > 直判: NaN 的比较恒为 False, 直判会让板上 NaN 静默通过
    bad = ~(np.abs(g - w) <= tol)
    if not bad.any():
        return []
    per = 16 // dtype.itemsize  # 每 16B 行的元素数
    lines = sorted({int(i) // per for i in np.flatnonzero(bad)})
    msgs = []
    for ln in lines:
        sl = slice(ln * per, (ln + 1) * per)
        err = np.abs(g[sl] - w[sl]).max()
        msgs.append(f"  偏移 0x{ln * 16:08X}: 最大误差 {err:.4g}; "
                    f"板上 {got[ln * 16:ln * 16 + 16].hex()} "
                    f"!= 参考 {want[ln * 16:ln * 16 + 16].hex()}")
    return msgs


# ---------------------------------------------------------------------------
# 上板流程
# ---------------------------------------------------------------------------

def run_case(spec: iq_map.IQSpec, host_only: bool = False) -> int:
    """跑一条用例; 返回 0=PASS/host-OK, 1=FAIL, 2=SKIP (IQ 未交付)."""
    label = f"{spec.phase}/{spec.case}"
    seed, _ = RECIPES[(spec.phase, spec.case)]
    inputs, ref = make_golden(spec)
    ins = " ".join(f"{k}{v.shape}" for k, v in inputs.items())
    if host_only:
        print(f"[{label}] host OK: {ins} -> out0{ref.shape} "
              f"{ref.dtype} (seed={seed!r})")
        return 0
    try:
        iq = iq_map.load_iq(spec)
    except FileNotFoundError as exc:
        print(f"[{label}] CASE SKIP: IQ 未交付 ({exc})")
        return 2
    except ValueError as exc:
        print(f"[{label}] CASE FAIL: IQ 文件非法 ({exc})")
        return 1
    print(f"[{label}] IQ {len(iq) // 16} 条; {ins} -> out0{ref.shape}")

    u280 = U280()
    u280.init_device()
    if _TEST_ADDR:
        in_addrs = [(0x1000 + i * 0x1000_0000)
                    for i in range(len(spec.inputs))]
        out_addr = in_addrs[-1] + 0x1000_0000
        iq = u280.adjust_addr(iq, in_addrs, [out_addr])
    else:
        in_addrs = u280.in_addrs[:len(spec.inputs)]
        out_addr = u280.out_addrs[0]
    if len(in_addrs) < len(spec.inputs):
        print(f"[{label}] CASE FAIL: 输入槽位 {len(spec.inputs)} 个, "
              f"u280.in_addrs 只提供 {len(in_addrs)} 个")
        return 1
    for (slot, arr), addr in zip(inputs.items(), in_addrs):
        u280.h2c(arr.tobytes(), addr, arr.nbytes)

    u280.execute(iq)
    got = u280.c2h(out_addr, ref.nbytes)
    if not isinstance(got, (bytes, bytearray)):
        print(f"[{label}] CASE FAIL: c2h 未返回数据 ({got!r}) — "
              f"U280 驱动接口尚未实现?")
        return 1

    diffs = diff_16b(bytes(got), ref.tobytes(), dtype=ref.dtype)
    if diffs:
        print(f"[{label}] CASE FAIL: {len(diffs)} 个 16B 行超出容差 "
              f"±{TOL} (最多列 8):")
        print("\n".join(diffs[:8]))
        return 1
    print(f"[{label}] CASE PASS")
    return 0


# ---------------------------------------------------------------------------
# pytest 入口 (host 侧, 无需板卡)
# ---------------------------------------------------------------------------

def _case_id(spec: iq_map.IQSpec) -> str:
    return f"{spec.phase}/{spec.case}"


def test_recipe_registry_covers_iq_map():
    """iq_map 每加一个登记项, 这里逼着同步加配方 (示例条目除外)."""
    registered = {(s.phase, s.case) for s in iq_map.IQ_MAP} - _IGNORE
    assert set(RECIPES) == registered, (
        f"iq_map 与 RECIPES 不同步: 缺配方 {sorted(registered - set(RECIPES))}, "
        f"多余 {sorted(set(RECIPES) - registered)}")


@pytest.mark.parametrize("spec", CASES, ids=_case_id)
def test_golden_host(spec):
    """host golden 自检: 生成数据并能通过登记项 shape/dtype 校验."""
    make_golden(spec)


@pytest.mark.parametrize("spec", CASES, ids=_case_id)
def test_golden_matches_npz(spec):
    """与 cases/*.npz golden 逐字节比对 (漂移防护; npz 缺失则 skip)."""
    seed, _ = RECIPES[(spec.phase, spec.case)]
    path = _NPZ_DIR / f"{seed}.npz"
    if not path.is_file():
        pytest.skip(f"golden 文件 {path.name} 不存在")
    inputs, ref = make_golden(spec)
    golden = np.load(path)
    for slot, arr in inputs.items():
        assert slot in golden, f"{slot}: golden 缺该键"
        assert golden[slot].tobytes() == arr.tobytes(), \
            f"{slot}: 与 golden {path.name} 不一致"
    assert "out0" in golden and golden["out0"].tobytes() == ref.tobytes(), \
        f"out0: 与 golden {path.name} 不一致"


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------

def _select(args) -> list[iq_map.IQSpec]:
    specs = CASES
    if args.phase:
        specs = [s for s in specs if s.phase == args.phase]
    if args.case:
        specs = [s for s in specs if s.case == args.case]
        if not specs:
            known = sorted({s.case for s in CASES if s.phase == args.phase})
            raise SystemExit(f"未知用例 {args.phase}/{args.case}; "
                             f"该 phase 已有: {known}")
    return specs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("phase", nargs="?", choices=[
                    "prefill", "decode", "common"])
    ap.add_argument("case", nargs="?")
    ap.add_argument("--host", action="store_true",
                    help="只做 host golden 自检, 不碰板卡")
    ap.add_argument("--list", action="store_true", help="列出全部用例后退出")
    args = ap.parse_args(argv)

    if args.list:
        for s in CASES:
            print(f"{s.phase}/{s.case} (owner: {s.owner}, "
                  f"iqfile: {s.iqfile or '-'})")
        return 0

    specs = _select(args)
    counts = {0: 0, 1: 0, 2: 0}
    for s in specs:
        counts[run_case(s, host_only=args.host)] += 1
    print("-" * 72)
    print(f"共 {len(specs)} 条: PASS/OK {counts[0]}, "
          f"SKIP (IQ 未交付) {counts[2]}, FAIL {counts[1]}")
    return 1 if counts[1] else 0


if __name__ == "__main__":
    sys.exit(main())
