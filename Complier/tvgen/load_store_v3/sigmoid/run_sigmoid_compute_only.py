#!/usr/bin/env python3
"""Sigmoid compute-only RTL 测试 (8 SMC, 跳过 LDB/STB)。

====================================================================
目的
====================================================================
单独测 sigmoid 的 compute 部分 (Phase0 upcast + Phase1 Exp + Phase2 Post),
不跑 LDB (HBM -> UR) 和 STB (UR -> HBM)。UR 通过 TB 的 $readmemh 在仿真开
始前直接预灌到位。验证: Phase2 结束后, UR bank3 是否= fp16 dest_low 形式
的 sigmoid(x)。

====================================================================
整体流程
====================================================================
1) 调用 gen_sigmoid_lsu_case 生成一个完整 L-C-S case 到 `<sim>/sigmoid/_lcs_tmp`
   它的 stage_1 IQ (compute) 就是我们需要的。
2) 把 stage_1 (compute) 的 iq_*.hex 拷贝到新 case `<sim>/sigmoid/compute_only` 的
   smi_iq_inst/stage_0/ 下。multi-stage TB 会扫 stage_0/stage_1/... 直到 data
   _list_inst_subq0.txt 找不到, 因此 stage_count=1 就跳过 LDB/STB。
3) 用 Python 重写 smc_N/ur_data/bank{0..7}.hex: 严格按
   sig_lsu_op.cpp::generate_hbm_data 的语义, 把"LDB 写完后 UR 应该的状态"
   预灌 (i.e. bank1=coeff, bank2=x, bank4=const, bank7=-1.0 的 fp16
   dest_low 格式)。
4) 生成 smc_N/output_bank/bank3_final.hex = host 黄金 sigmoid(x) (fp16
   dest_low 格式)。
5) 可选: 调 smsim 跑 rtl + verify bank3 dump 与 golden 比对。

====================================================================
用法
====================================================================
  python3 run_sigmoid_compute_only.py [--elements 1000] [--seed 42] \\
      [--run] [--verify]

  --elements N    总 fp16 元素数 (默认 1000)
                  per-SMC 均分 ceil(N/8), 向上 pad 到 4 的倍数 (word 大小)
  --seed S        随机种子 (默认 42)
  --run           实际调 smsim 跑 RTL
  --verify        跑完以后对比 bank3 dump 和 golden
  --tmp-only      只生成 L-C-S tmp case, 不做 compute_only 改组
====================================================================
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

# ============================================================================
# 路径常量
# ============================================================================
_THIS = Path(__file__).resolve()
# load_store_v3/sigmoid/run_*.py -> sigmoid[0] -> load_store_v3[1] -> tvgen[2]
#   -> 3_tool[3] -> v1.0[4] -> GPLPU[5] -> 1_ip[6] -> ipset[7]
REPO_ROOT = _THIS.parents[7]
WKSP = REPO_ROOT / "1_ip/GPLPU/v1.0"
TVGEN_DIR = WKSP / "3_tool/tvgen"
GEN_BIN = TVGEN_DIR / "load_store_v3/out/gen_sigmoid_lsu_case"
TB_DIR = WKSP / "2_verification/aiacc/testbench"
SIM_DIR = TB_DIR / "sim"
ENV_SH = TB_DIR / "scripts/smsim/env_smtools.sh"

CASE_NAME = "sigmoid/compute_only"
CASE_ABS = SIM_DIR / "sigmoid/compute_only"
CASE_TMP = SIM_DIR / "sigmoid/_lcs_tmp"

sys.path.insert(0, str(TVGEN_DIR / "op/exp"))
from exp_host_golden import host_exp_f32  # noqa: E402

NUM_SMC = 8
UR_BANK_DEPTH = 256  # TB 约定的 UR bank 行数
NEWTON_MAGIC = 0x7EF311C7
NEWTON_ITERS = 2

# ============================================================================
# 复刻 sig_lsu_op.cpp::generate_hbm_data 的常数 (确保与 RTL IQ 假设一致)
# ============================================================================
K_BANK_1_COEFF_WORDS = 5         # bank1 word0..4 = Remez c4..c0 (高次在前)
K_BANK_4_CONST_WORDS = 14        # bank4 word0..13 = exp/sigmoid 常数表
K_BANK_7_NEGONE_WORDS = 2        # bank7 word0..1 = -1.0 fp16

# fp16 bits of Remez coefficients (from exp_decompose.h::kRemezCoeff,
# 按下标 0..4 存 c0..c4, 但 bank1 要 c4 在 word0, c0 在 word4)
# 具体 float:
#   c0 = 0.99999994f
#   c1 = 0.69314606f
#   c2 = 0.24023668f
#   c3 = 0.05559393f
#   c4 = 0.00943751f
K_REMEZ_COEFF_F32 = [
    0.99999994,
    0.69314606,
    0.24023668,
    0.05559393,
    0.00943751,
]
K_LOG2E = 1.44269504089
K_SQRT2 = 1.41421356237
K_EXP_K_MIN = -126
K_EXP_K_MAX = 127


# ============================================================================
# FP16 / 打包工具 (对齐 sig_lsu_op.cpp 的 pack_fp16_destlow / append_destlow_word)
# ============================================================================
def fp16_bits(f: float) -> int:
    """FP32 -> FP16 bits (RN) — 与 app::float32_to_float16 对齐。"""
    return struct.unpack("<H", struct.pack("<e", float(f)))[0]


def fp16_to_f32(bits: int) -> float:
    """FP16 bits -> FP32 值。"""
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def pack_destlow_lane(fp16b: int) -> int:
    """单 lane 32-bit: 低 16 = fp16 bits, 高 16 = 0。"""
    return fp16b & 0xFFFF


def pack_destlow_word(lanes4: list[int]) -> bytes:
    """打包 4 lane 为 16 byte (little-endian 4B/lane)。"""
    assert len(lanes4) == 4
    out = bytearray(16)
    for l in range(4):
        struct.pack_into("<I", out, l * 4, pack_destlow_lane(lanes4[l]))
    return bytes(out)


def ur_word_to_hex_line(raw16: bytes) -> str:
    """TB $readmemh 每行 32 hex char 大端 (byte[15] 在前)。"""
    assert len(raw16) == 16
    return raw16[::-1].hex()


# ============================================================================
# per-SMC 输入数据生成 (与 sig_lsu_op.cpp::generate_hbm_data 完全对齐)
# ============================================================================
class _Mt19937:
    """简单的 std::mt19937 + std::uniform_real_distribution 复刻 (近似, 不严格

    — sigmoid 不与 LSU 比 per-bit, 只作为 RTL 输入扰动; golden 是 pure host).

    直接使用 python 的 random 模块 (MT19937 同样是 MT19937), 但 C++ 版
    std::uniform_real_distribution 用 53-bit float, python 默认对应
    range [0,1)。所以采样只要保持均匀, 不影响 golden 对比。
    """

    def __init__(self, seed: int) -> None:
        self._rng = __import__("random").Random(seed)

    def uniform(self, lo: float, hi: float) -> float:
        return self._rng.uniform(lo, hi)


# 前 8 lane 固定边界值 (对齐 sig_lsu_op.cpp line 275)
FIXED_8 = [0.0, 1.0, -1.0, 4.0, -4.0, 8.0, -8.0, 2.0]


def gen_x_for_smc(smc_id: int, seed: int, n_lanes: int) -> list[float]:
    """生成 per-SMC 的 fp32 x 值 (n_lanes = wc * 4)。"""
    # per-SMC 种子: seed + smc_id*1000 (对齐 C++ 版)
    rng = _Mt19937(seed + smc_id * 1000)
    xs = []
    for i in range(n_lanes):
        if i < len(FIXED_8):
            xs.append(FIXED_8[i])
        else:
            xs.append(rng.uniform(-5.0, 3.3))
    return xs


# ============================================================================
# UR 预灌: 复刻 sig_lsu_op.cpp::generate_hbm_data 的 bank 布局
# ============================================================================
def build_bank2_input(xs_f32: list[float], wc: int) -> bytes:
    """bank2 = x (fp16 dest_low), 共 wc word, 每 word 4 lane。"""
    out = bytearray()
    for w in range(wc):
        lanes4 = [fp16_bits(xs_f32[w * 4 + l]) for l in range(4)]
        out += pack_destlow_word(lanes4)
    return bytes(out)


def build_bank1_coeff() -> bytes:
    """bank1 = Remez 系数, word0..4 = c4..c0 (高次在前), fp16 dest_low bc。"""
    out = bytearray()
    # word0=c4, word1=c3, word2=c2, word3=c1, word4=c0
    for w in range(K_BANK_1_COEFF_WORDS):
        c_f32 = K_REMEZ_COEFF_F32[K_BANK_1_COEFF_WORDS - 1 - w]
        c_h = fp16_bits(c_f32)
        out += pack_destlow_word([c_h, c_h, c_h, c_h])
    return bytes(out)


def build_bank4_const() -> bytes:
    """bank4 = exp/sigmoid 常数表 word0..13 (对齐 sig_lsu_op.cpp:307-336)。

    """
    def _broadcast4(h16: int) -> bytes:
        return pack_destlow_word([h16, h16, h16, h16])

    words: list[bytes] = []
    # word0: log2(e)
    words.append(_broadcast4(fp16_bits(K_LOG2E)))
    # word1: bias=15 (整数位模式, 供 INT/INTTOFP 用, 不是 fp16(15))
    words.append(_broadcast4(15))
    # word2: shift=10
    words.append(_broadcast4(10))
    # word3: 0.5
    words.append(_broadcast4(fp16_bits(0.5)))
    # word4: 1.0 (sigmoid const_one)
    words.append(_broadcast4(fp16_bits(1.0)))
    # word5: int_one = 1
    words.append(_broadcast4(1))
    # word6: int_zero = 0
    words.append(_broadcast4(0))
    # word7: sqrt(2)
    words.append(_broadcast4(fp16_bits(K_SQRT2)))
    # word8: 2.0 (sigmoid const_two, Newton 用)
    words.append(_broadcast4(fp16_bits(2.0)))
    # word9: MAGIC 低 16 bit (对 fp16 dest_low 语义; 见 DATA_FLOW.md bug-D)
    words.append(_broadcast4(NEWTON_MAGIC & 0xFFFF))
    # word10: kMin = -126 的 fp16 位 (subnormal 会 flush, RTL 也等同)
    words.append(_broadcast4(fp16_bits(float(K_EXP_K_MIN))))
    # word11: kMax = +127
    words.append(_broadcast4(fp16_bits(float(K_EXP_K_MAX))))
    # word12: +Inf fp16
    words.append(_broadcast4(0x7C00))
    # word13: RN magic 1.5*2^10 = 0x6600
    words.append(_broadcast4(0x6600))
    assert len(words) == K_BANK_4_CONST_WORDS
    return b"".join(words)


def build_bank7_negone() -> bytes:
    """bank7 = -1.0 fp16 broadcast @ word0..1。"""
    out = bytearray()
    neg_one = fp16_bits(-1.0)
    for _ in range(K_BANK_7_NEGONE_WORDS):
        out += pack_destlow_word([neg_one, neg_one, neg_one, neg_one])
    return bytes(out)


def build_zero_bank() -> bytes:
    return b"\x00" * (UR_BANK_DEPTH * 16)


# ============================================================================
# 文件写盘辅助
# ============================================================================
def write_hex_lines(path: Path, blob: bytes) -> None:
    """把 bytes 按 16B/行写 hex (大端) 到 path; pad 到 UR_BANK_DEPTH 行 0。"""
    lines = [
        ur_word_to_hex_line(blob[i : i + 16])
        for i in range(0, len(blob), 16)
        if len(blob[i : i + 16]) == 16
    ]
    while len(lines) < UR_BANK_DEPTH:
        lines.append("0" * 32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines[:UR_BANK_DEPTH]) + "\n", encoding="utf-8")


def write_ur_data_for_smc(smc: int, xs_f32: list[float], wc: int, case_dir: Path) -> None:
    """写 smc_<N>/ur_data/bank{0..7}.hex, 即 compute 前的 UR 状态。"""
    ur = case_dir / f"smc_{smc}" / "ur_data"
    ur.mkdir(parents=True, exist_ok=True)

    # bank0 = EXP r_bank=0 内部暂存 — LDB 后不写, 初始 0
    write_hex_lines(ur / "bank0.hex", build_zero_bank())
    # bank1 = Remez coeff
    write_hex_lines(ur / "bank1.hex", build_bank1_coeff())
    # bank2 = x (fp16 dest_low)
    write_hex_lines(ur / "bank2.hex", build_bank2_input(xs_f32, wc))
    # bank3 = compute output bucket (FPtoFP 终点), 初始 0
    write_hex_lines(ur / "bank3.hex", build_zero_bank())
    # bank4 = const
    write_hex_lines(ur / "bank4.hex", build_bank4_const())
    # bank5 = denom scratch, 初始 0
    write_hex_lines(ur / "bank5.hex", build_zero_bank())
    # bank6 = newton x_n scratch, 初始 0
    write_hex_lines(ur / "bank6.hex", build_zero_bank())
    # bank7 = -1.0
    write_hex_lines(ur / "bank7.hex", build_bank7_negone())


def write_data_list_smc(smc: int, case_dir: Path) -> None:
    """smc_<N>/data_list_smc<N>_subq0.txt — 告诉 TB 每个 bank 装载哪个 hex。"""
    smc_dir = case_dir / f"smc_{smc}"
    lines = []
    for bank in range(8):
        if smc == 0:
            mem = (
                f"dut.u_smc.u_user_register.bram_bank_inst[{bank}]"
                ".u_bank_sram.memory_array"
            )
        else:
            mem = (
                f"dut.gen_smc_extra.smc_more[{smc}].u_smc_more.u_user_register"
                f".bram_bank_inst[{bank}].u_bank_sram.memory_array"
            )
        path = (smc_dir / "ur_data" / f"bank{bank}.hex").resolve()
        lines.append(f"{mem} {path}")
    (smc_dir / f"data_list_smc{smc}_subq0.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def write_golden_bank3(smc: int, xs_f32: list[float], n_valid: int, wc: int,
                        case_dir: Path) -> None:
    """写 smc_<N>/output_bank/bank3_final.hex = golden fp16 dest_low。

    Host 金模型与 sig_lsu_op.cpp::generate_golden_for_smc 完全一致:
      y = 1/(1 + e^{-x})  其中 e^{-x} = host_exp_f32(-x) 含 k<-126->0 / k>=127->+Inf
      经 Newton-Raphson 迭代 kSigNewtonIters 次求 1/(1+e)
    """
    blob = bytearray()
    for w in range(wc):
        lanes4: list[int] = []
        for l in range(4):
            idx = w * 4 + l
            x = xs_f32[idx] if idx < n_valid else 0.0
            e = host_exp_f32(-x)
            if math.isinf(e) and e > 0:
                y32 = 0.0
            else:
                y32 = _newton_recip(1.0 + e, NEWTON_ITERS)
            lanes4.append(fp16_bits(y32))
        blob += pack_destlow_word(lanes4)
    out_dir = case_dir / f"smc_{smc}" / "output_bank"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_hex_lines(out_dir / "bank3_final.hex", bytes(blob))


def _newton_recip(d: float, iters: int) -> float:
    """FP32 Newton-Raphson 1/d (与 sig_lsu_op.cpp::sig_newton_recip 对齐)。"""
    d_bits = struct.unpack("<I", struct.pack("<f", float(d)))[0]
    x0_bits = (NEWTON_MAGIC - d_bits) & 0xFFFFFFFF
    x = struct.unpack("<f", struct.pack("<I", x0_bits))[0]
    for _ in range(iters):
        x = float(struct.unpack("<f", struct.pack("<f", x * (2.0 - d * x)))[0])
    return x


def write_meta(case_dir: Path, wc: int) -> None:
    meta = {
        "op": "sigmoid",
        "mode": "compute_only",
        "num_smc": NUM_SMC,
        "out_bank": 3,
        "out_words": wc,
        "in_words": wc,
        "word_bytes": 16,
        "phase_bodies": {"P0": 30, "P1": "/sig README.md=phase1_merged", "P2": 125},
        "note": "compute-only case; only stage_0 present (compute IQ); "
                "UR preloaded from ur_data/bankN.hex via TB $readmemh",
    }
    (case_dir / "meta_v3.json").write_text(json.dumps(meta, indent=2) + "\n",
                                            encoding="utf-8")


def write_hbm_init_empty(case_dir: Path, num_smc: int) -> None:
    """TB 要求 hbm_init/memory_init{N+1}.hex 存在 (即使不读); 写 0 word。"""
    hbm_dir = case_dir / "hbm_init"
    hbm_dir.mkdir(parents=True, exist_ok=True)
    for smc in range(num_smc):
        p = hbm_dir / f"memory_init{smc+1}.hex"
        p.write_text("0" * 32 + "\n", encoding="utf-8")


# ============================================================================
# 主流程
# ============================================================================
def build_lcs_tmp_tmp(seed: int, wc: int) -> None:
    """跑 gen_sigmoid_lsu_case 生成完整 L-C-S case 到 _lcs_tmp (后面提取 stage_1)。"""
    if not GEN_BIN.is_file():
        raise SystemExit(
            f"gen_sigmoid_lsu_case 未编译: {GEN_BIN}\n"
            "  先跑: cd load_store_v3 && ./run_rtl_test_v3.sh sigmoid --seed 42 --no-rebuild"
        )
    os.environ["SIGMOID_ONCHIP_UPCAST"] = "1"
    os.environ["LSU_WC"] = str(wc)
    CASE_TMP.parent.mkdir(parents=True, exist_ok=True)
    if CASE_TMP.exists():
        shutil.rmtree(CASE_TMP)
    (CASE_TMP / "hbm_init").mkdir(parents=True)
    print(f"[lcs_tmp] gen_sigmoid_lsu_case {CASE_TMP} {CASE_TMP/'hbm_init'} {seed}")
    r = subprocess.run(
        [str(GEN_BIN), str(CASE_TMP), str(CASE_TMP / "hbm_init"), str(seed)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        raise SystemExit("gen_sigmoid_lsu_case failed")
    for ln in r.stdout.splitlines():
        if "SigLsu" in ln or "body_total" in ln or "steps=" in ln:
            print(" ", ln)


def extract_compute_stage_to_new_case(case_dir: Path) -> None:
    """把 _lcs_tmp/smi_iq_inst/stage_1 拷贝成 case_dir/smi_iq_inst/stage_0。"""
    src = CASE_TMP / "smi_iq_inst" / "stage_1"
    if not src.is_dir():
        raise SystemExit(f"stage_1 not found under {CASE_TMP}")
    dst = case_dir / "smi_iq_inst" / "stage_0"
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)
    # 修 data_list_inst_subq0.txt 里绝对路径中的 /stage_1/ -> /stage_0/
    for f in dst.glob("*.txt"):
        s = f.read_text()
        s = s.replace("/stage_1/", "/stage_0/")
        f.write_text(s)
    print(f"[restructured] {dst}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--elements", type=int, default=1000,
                    help="总 fp16 元素数, 均分 8 SMC (默认 1000)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run", action="store_true", help="生成后调 smsim 跑 RTL")
    ap.add_argument("--verify", action="store_true",
                    help="smsim 完 后比对 bank3 dump 与 golden")
    ap.add_argument("--verify-only", action="store_true",
                    help="只对比既有 RTL 结果 (不再生成/跑 RTL)")
    ap.add_argument("--tmp-only", action="store_true")
    args = ap.parse_args()

    # ---- 1) 决定 wc ----
    # 每 SMC n = ceil(elements/8); word = ceil(n/4)
    per_smc_elems = math.ceil(args.elements / NUM_SMC)
    wc = math.ceil(per_smc_elems / 4)
    if wc > 128:
        raise SystemExit(f"wc={wc} > 128 (LSU_WC 上限); 请降低 elements")
    # n_valid per SMC = per_smc_elems (不带 pad); 总 word = wc (pad x=0)

    if not args.verify_only:
        print(f"[+] seed={args.seed}  total_elements={args.elements}  "
              f"per_smc_elems={per_smc_elems}  wc={wc} word  total={wc*4} elem/SMC")
        print(f"[+] case dir: {CASE_ABS}")

        # ---- 2) 生成 L-C-S tmp case ----
        build_lcs_tmp_tmp(args.seed, wc)
        if args.tmp_only:
            print(f"[done] tmp case at {CASE_TMP}")
            return 0

        # ---- 3) 重组到 compute_only ----
        if CASE_ABS.exists():
            shutil.rmtree(CASE_ABS)
        CASE_ABS.mkdir(parents=True)
        extract_compute_stage_to_new_case(CASE_ABS)

        # ---- 4) per-SMC UR preload + data_list + golden ----
        print(f"  以下每 SMC 实际写入 {per_smc_elems} 个有效随机数 "
              f"(每 SMC 占 {wc} word × 4 lane = {wc*4} 容量, pad 0 补满); "
              f"8 SMC 共 {NUM_SMC * per_smc_elems} 个数")
        for smc in range(NUM_SMC):
            xs_f32 = gen_x_for_smc(smc, args.seed, wc * 4)
            write_ur_data_for_smc(smc, xs_f32, wc, CASE_ABS)
            write_data_list_smc(smc, CASE_ABS)
            write_golden_bank3(smc, xs_f32, per_smc_elems, wc, CASE_ABS)
            # 打头 8 个示例 (前 8 lane 是硬编码 FIXED_8, 之后才是真随机)
            head8 = ", ".join(f"{v:.4g}" for v in xs_f32[:8])
            tail2 = ", ".join(f"{v:.4g}" for v in xs_f32[-2:])
            print(f"  SMC{smc}: x[0..7]={head8} … x[-2:]={tail2}  "
                  f"(共 {wc*4} 个, 有效 {per_smc_elems})")

        # ---- 5) hbm_init 空文件 + meta ----
        write_hbm_init_empty(CASE_ABS, NUM_SMC)
        write_meta(CASE_ABS, wc)
        print(f"[+] case written: {CASE_ABS}")

    # ---- 6) 可选: smsim ----
    if args.run:
        cmd = (
            f"source {REPO_ROOT}/bootenv 2>/dev/null; "
            f"cd {CASE_ABS} && smsim -s aiacc_ms -vcs -immed -rm_prev_results"
        )
        print(f"[+] running: smsim -s aiacc_ms (in {CASE_ABS})")
        r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
        tail = r.stdout[-3000:] if r.stdout else ""
        print(tail)
        if r.returncode != 0:
            print("[!] smsim 报告 fail (通常是 verify 不通过), "
                  "但 RTL 已跑完, UR dump 已生成. 继续走 --verify 分析.")
            if r.stderr:
                print(r.stderr[-1000:])
        results = sorted(CASE_ABS.glob("results.aiacc_ms.*"))
        if results:
            print(f"[results] {results[-1]}")

    # ---- 7) 可选: verify ----
    # 对比规则: 每 lane RTL bank3 dump vs Host golden vs math.sigmoid
    #   - 数值: 解析 fp16 dest_low lane (低 16 bit) -> float
    #   - ULP:  FP16(RTL) vs FP16(Host) 位序差 (0 = 完全相等)
    #   - PASS: 全部 lane ULP<=0 (严格一致);  否则报告全部差异
    if args.verify or args.verify_only:
        res_dirs = sorted(CASE_ABS.glob("results.aiacc_ms.*/dumps"))
        if not res_dirs:
            print("[!] 未找到 results 目录; 请先 --run 再 --verify")
            return 1
        dump_root = res_dirs[-1]
        print(f"[verify] 对比 {dump_root} 的 bank3 dump vs host 黄金 (共 {NUM_SMC} SMC, "
              f"每 SMC {wc} word × 4 lane = {wc*4} 个数, 总数 = {NUM_SMC*wc*4}, "
              f"其中有效 = {args.elements})")

        total_pts = 0
        total_ulp_eq_0 = 0
        total_ulp_max = 0
        all_rows = []
        smc_summary = []

        for smc in range(NUM_SMC):
            rtl_path = dump_root / f"smc_{smc}" / f"ur_result_smc_{smc}_bank3.hex"
            xs_f32 = gen_x_for_smc(smc, args.seed, wc * 4)
            if not rtl_path.exists():
                print(f"  [!] SMC{smc}: 缺 RTL dump {rtl_path}")
                smc_summary.append((smc, per_smc_elems, -1, "MISSING"))
                continue

            rtl_vals = _load_bank3_fp16(rtl_path, wc * 4)

            smc_ulp_max = 0
            smc_eq_0 = 0
            smc_pts = min(per_smc_elems, wc * 4)
            for i in range(smc_pts):
                x = xs_f32[i]
                y_rtl = rtl_vals[i]
                e = host_exp_f32(-x)
                if math.isinf(e) and e > 0:
                    y_host = 0.0
                else:
                    y_host = _newton_recip(1.0 + e, NEWTON_ITERS)
                if x >= 0:
                    y_math = 1.0 / (1.0 + math.exp(-x))
                else:
                    z = math.exp(x)
                    y_math = z / (1.0 + z)

                ulp = _ulp_fp16(y_rtl, y_host)
                total_pts += 1
                if ulp == 0:
                    total_ulp_eq_0 += 1
                    smc_eq_0 += 1
                total_ulp_max = max(total_ulp_max, ulp)
                smc_ulp_max = max(smc_ulp_max, ulp)
                all_rows.append({
                    "smc": smc, "i": i, "x": x,
                    "y_rtl": y_rtl, "y_host": y_host, "y_math": y_math,
                    "rtl_h": f"{fp16_bits(y_rtl):04x}",
                    "host_h": f"{fp16_bits(y_host):04x}",
                    "math_h": f"{fp16_bits(y_math):04x}",
                    "ulp_host": ulp,
                })
            smc_summary.append((smc, smc_pts, smc_ulp_max,
                                "PASS" if smc_ulp_max == 0 else "FAIL"))

        # ---- 汇总表 ----
        print()
        print("=" * 78)
        print(f"  SMC 汇总 (每 SMC {per_smc_elems} 有效点)")
        print("=" * 78)
        print(f"  {'SMC':>4} {'有效点':>6} {'最大ULP':>8} {'判定':>6}")
        for s, n, u, verdict in smc_summary:
            print(f"  {s:>4} {n:>6} {u:>8} {verdict:>6}")
        print()
        print(f"  总点数={total_pts}   ULP=0 的点={total_ulp_eq_0} "
              f"({100.0*total_ulp_eq_0/max(total_pts,1):.1f}%)   "
              f"最大 ULP = {total_ulp_max}")
        print()

        # ---- 明细 (前 32 行 + 每 SMC 1 个最差样本) ----
        print("=" * 78)
        print("  明细样本 (前 8 行 + 每 SMC 最差 1 行)")
        print("=" * 78)
        print(f"  {'smc':>4} {'i':>4} {'x':>10} {'y_rtl':>10} {'y_host':>10} "
              f"{'y_math':>10} {'rtl_h':>7} {'host_h':>7} {'ulp':>5}")
        # 前 8
        for r in all_rows[:8]:
            print(f"  {r['smc']:>4} {r['i']:>4} {r['x']:>10.5f} {r['y_rtl']:>10.6f} "
                  f"{r['y_host']:>10.6f} {r['y_math']:>10.6f} "
                  f"{r['rtl_h']:>7} {r['host_h']:>7} {r['ulp_host']:>5}")
        # 每 SMC 最差 1 行
        for s in range(NUM_SMC):
            rs = [r for r in all_rows if r['smc'] == s]
            if not rs:
                continue
            worst = max(rs, key=lambda r: r['ulp_host'])
            print(f"  {worst['smc']:>4} {worst['i']:>4} {worst['x']:>10.5f} "
                  f"{worst['y_rtl']:>10.6f} {worst['y_host']:>10.6f} "
                  f"{worst['y_math']:>10.6f} {worst['rtl_h']:>7} "
                  f"{worst['host_h']:>7} {worst['ulp_host']:>5}   (worst)")

        # 把完整明细写到磁盘
        detail = CASE_ABS / "compare_detail.json"
        detail.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
        print(f"\n  完整明细: {detail}")

        ok = total_ulp_max == 0
        print()
        print("=" * 78)
        print(f"  判定: {'PASS — 全部 ULP=0' if ok else f'FAIL — 最大 ULP={total_ulp_max}'}")
        print("=" * 78)
        return 0 if ok else 2

    print("[done]  文件已生成; 加 --run 再 --verify 跑 RTL")
    return 0


def _load_bank3_fp16(path: Path, n: int) -> list[float]:
    """读 bank3 dump 的 fp16 dest_low: 每行 16 byte, 每 lane 低 16 bit 是 fp16。"""
    vals: list[float] = []
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s:
            continue
        raw = bytes.fromhex(s)[::-1]   # hex 大端 → bytes 小端
        for li in range(4):
            (h,) = struct.unpack_from("<H", raw, li * 4)
            vals.append(fp16_to_f32(h))
            if len(vals) >= n:
                return vals[:n]
    return vals[:n]


def _ulp_fp16(a: float, b: float) -> int:
    """FP16 网格上的 ULP 距离。"""
    ha, hb = fp16_bits(a), fp16_bits(b)
    def to_ord(h: int) -> int:
        return -(h & 0x7FFF) if (h & 0x8000) else (h & 0x7FFF)
    # Inf/NaN 相等才算 0
    if (ha & 0x7C00) == 0x7C00 or (hb & 0x7C00) == 0x7C00:
        return 0 if ha == hb else 0x7FFF
    return abs(to_ord(ha) - to_ord(hb))


if __name__ == "__main__":
    sys.exit(main())
