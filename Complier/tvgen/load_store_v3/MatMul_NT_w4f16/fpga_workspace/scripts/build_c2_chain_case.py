#!/usr/bin/env python3
"""build_c2_chain_case.py — C2 板上链式验收包构建器（down_dec: A=gate_up 输出链入）。

golden 数学与生成器 compute_bank2_golden_m1_ktile 逐位一致（op.cpp:1519）：
  per k-block kb (43 块 × 256 k)，per 列 c:
    r=0..7: k0=kb*256+32r; g=k0//128
      partial = Σ_{t=0..31} f32( f16(A[k0+t]) * f32(q[k][c]-zp[g][c]) )   # 顺序 f32 加
      acc_kb += f32(partial * f16(scale[g][c]))                            # 顺序 f32
    返回 bank2_out: lane j(偏移4j) = scaled[3-j] = 列 4s+j 的 kb partial
  跨 kb: acc[j] += blk[j]  (f32 顺序)
  pack_f16(out_words=2): acc resize 16 (row1=0); word0 字节4n=f16(acc[n])(RNE), 字节4n+2=0
  bank6 文件 = 256 行 16B MSB-first（与包内模板一致）

用法:
  build_c2_chain_case.py validate            # 原始 A 复算全部 128 tile golden, 逐字节对包内 golden
  build_c2_chain_case.py build <outdir>      # 生成 C2 包树（chained A + 全部 128 tile 重算 golden）
  build_c2_chain_case.py tar <outdir>        # 打包 tar.gz + SHA256SUMS
"""
import os
import shutil
import struct
import sys
import tarfile
import hashlib
from pathlib import Path

WK = Path("/home/wenyang.zhang/aiacc/ipset/1_ip/GPLPU/v1.0/3_tool/tvgen/load_store_v3/MatMul_NT_w4f16/fpga_workspace")
PKG_SRC = Path("/tmp/c2_peek/down_dec_t0")          # 已解包的官方包（2026-10-22 修复版）
CHAIN_A = WK / "chain_out/slot_a_down_dec_from_gate_up.hex"
TD_CONS = WK / "tensors/m1_k11008_n4096"             # consumer(down) B/scale/zp
PROD_BUNDLES = WK / "bundles/gate_up_dec"

K, N, GROUP = 11008, 4096, 128
NTILES = N // 32
NKB = K // 256  # 43


def rf32(x):
    """f64 -> f32 舍入回读（模拟 C++ float 运算的每次舍入）。"""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def load_consumer_tensors():
    bq = (TD_CONS / "bq_11008x4096_u4.bin").read_bytes()
    G = K // GROUP
    sc = struct.unpack(f"<{G * N}e", (TD_CONS / f"scale_{G}x{N}_f16.bin").read_bytes())
    zp = (TD_CONS / f"zp_{G}x{N}_u4.bin").read_bytes()
    return bq, sc, zp


def golden_smc_word0(a16, bq, sc, zp, smc, col_base):
    """单 SMC 的 acc[0..3]（f32，物理 lane 序 acc[j]=列 4s+j），跨 43 kb 归约。"""
    acc = [0.0, 0.0, 0.0, 0.0]
    for kb in range(NKB):
        blk = [0.0, 0.0, 0.0, 0.0]  # blk[j] = 本 kb 列 4s+j 的 partial（= scaled[3-j] 写序还原）
        for n in range(4):          # scaled[n] = 列 col_base+4s+n
            col = col_base + 4 * smc + n
            acc_kb = 0.0
            for r in range(8):
                k0 = kb * 256 + r * 32
                g = k0 // GROUP
                zpv = zp[g * N + col] & 0xF
                scv = f16(sc[g * N + col])
                partial = 0.0
                for t in range(32):
                    k = k0 + t
                    diff = float((bq[k * N + col] & 0xF) - zpv)
                    partial = rf32(partial + rf32(f16(a16[k]) * f16(diff)))
                acc_kb = rf32(acc_kb + rf32(partial * scv))
            blk[3 - n] = acc_kb      # write_fp32_le(0,scaled[3]) -> lane j=scaled[3-j]
        for j in range(4):
            acc[j] = rf32(acc[j] + blk[j])
    return acc


def bank6_bytes(acc):
    """acc[n] = 列 4s+(3-n) 的 f32（物理 lane 序）-> 4096B bank6 镜像（word0 有效，其余零）。"""
    buf = bytearray(4096)
    for n in range(4):
        struct.pack_into("<e", buf, 4 * n, acc[n])      # pack_f16: 字节4n=f16(acc[n]), 4n+2=f16(0)
    return bytes(buf)


def to_hex_lines(buf):
    return "\n".join(buf[i:i + 16][::-1].hex() for i in range(0, len(buf), 16)) + "\n"


def load_chain_a():
    """从 producer golden 重建链式逻辑 A16[K]（不经 chain 镜像，源头一致）。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("cr", str(WK / "scripts/chain_repack.py"))
    cr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cr)
    a = [0.0] * K
    for t in range(344):
        st = cr.stitched_from_golden(PROD_BUNDLES / f"tile_{t:04d}/golden", 1)
        logical = cr.deinterleave(st, 1, 1)[0]
        a[32 * t:32 * t + 32] = logical
    return a


def load_original_a():
    raw = (TD_CONS / "a_1x11008_f32.bin").read_bytes()
    return [f16(x) for x in struct.unpack(f"<{K}f", raw)]


def golden_file_bytes(a16, bq, sc, zp, tile):
    """一个 tile 全部 8 SMC 的 bank6 文件内容。返回 {smc: bytes}。"""
    out = {}
    col_base = 32 * tile
    for s in range(8):
        acc = golden_smc_word0(a16, bq, sc, zp, s, col_base)
        out[s] = bank6_bytes(acc)
    return out


def validate():
    bq, sc, zp = load_consumer_tensors()
    a16 = load_original_a()
    bad = 0
    for t in range(NTILES):
        mine = golden_file_bytes(a16, bq, sc, zp, t)
        for s in range(8):
            ref = b""
            for ln in (PKG_SRC / f"tiles/tile_{t:04d}/golden/smc_{s}/output_bank/bank6_final.hex").read_text().splitlines():
                if ln.strip():
                    ref += bytes.fromhex(ln.strip())[::-1]
            if mine[s] != ref:
                d = next(i for i in range(min(len(ref), len(mine[s]))) if mine[s][i] != ref[i])
                print(f"  MISMATCH tile {t} smc {s} first diff byte {d}: "
                      f"mine={mine[s][max(0,d-2):d+2].hex()} ref={ref[max(0,d-2):d+2].hex()}")
                bad += 1
        if t % 32 == 31:
            print(f"[validate] {t + 1}/{NTILES} tiles checked", flush=True)
    print("GOLDEN_BITEXACT_ALL_1024_FILES" if bad == 0 else f"GOLDEN_MISMATCH_{bad}")
    return bad == 0


def build(outdir):
    outdir = Path(outdir)
    if outdir.exists():
        shutil.rmtree(outdir)
    # 解引用拷贝（-aL），之后 a_tensor 统一换成链镜像（全部 tile 共享同一 A）。
    shutil.copytree(PKG_SRC, outdir, symlinks=False)
    a16 = load_chain_a()
    bq, sc, zp = load_consumer_tensors()
    chain_hex = CHAIN_A.read_text()
    for t in range(NTILES):
        td = outdir / f"tiles/tile_{t:04d}"
        (td / "segments/slot_a_tensor.hex").write_text(chain_hex)
        golden = golden_file_bytes(a16, bq, sc, zp, t)
        for s in range(8):
            (td / f"golden/smc_{s}/output_bank/bank6_final.hex").write_text(to_hex_lines(golden[s]))
        if t % 32 == 31:
            print(f"[build] {t + 1}/{NTILES} tiles", flush=True)
    # README 追加说明
    readme = outdir / "README.md"
    with readme.open("a") as f:
        f.write("\n\n## C2 chained 变体（2026-10-23）\n"
                "A = gate_up_dec 344 tile golden 输出经 host repack（chain_repack.py）灌入；\n"
                "golden 按生成器语义从链式 A 重算（build_c2_chain_case.py，原始 A 复算 128 tile 已逐字节验证）。\n"
                "用途：板上验证 host repack 数据通路（无 SwiGLU 的纯搬运链）。\n")
    print(f"BUILD_OK {outdir}")


def make_tar(outdir):
    outdir = Path(outdir)
    # 重新生成 PACKAGE_SHA256SUMS（相对路径，跟符号链接）
    sums = []
    for p in sorted(outdir.rglob("*")):
        if p.is_file() and p.name != "PACKAGE_SHA256SUMS.txt":
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            sums.append(f"{h}  {p.relative_to(outdir)}")
    (outdir / "PACKAGE_SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    tar_path = outdir.parent / f"{outdir.name}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(outdir, arcname=outdir.name)
    print(f"TAR_OK {tar_path}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "validate":
        sys.exit(0 if validate() else 1)
    elif mode == "build":
        build(sys.argv[2])
    elif mode == "tar":
        make_tar(sys.argv[2])
    else:
        sys.exit(__doc__)
