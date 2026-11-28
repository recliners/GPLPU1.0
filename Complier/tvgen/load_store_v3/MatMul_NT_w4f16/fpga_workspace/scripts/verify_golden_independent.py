#!/usr/bin/env python3
"""独立复算 golden（纯 stdlib）：原始张量 -> 参考反量化矩阵乘 -> 对比 bundle golden。

不经过生成器 golden 代码路径。out[r][c] = sum_k A[r][k] * (bq[k,c]-zp[k//128,c]) * scale[k//128,c]
golden 布局：每 SMC 一 bank6 hex，16B beat MSB-first；块0 word0 字节 4n 的 f16 = 行0 列 4s+(3-n)。
"""
import sys, struct
from pathlib import Path

WK = Path("/home/wenyang.zhang/aiacc/ipset/1_ip/GPLPU/v1.0/3_tool/tvgen/load_store_v3/MatMul_NT_w4f16/fpga_workspace")
SHAPES = {  # shape -> (tensor_dir, K, N)
    "down_dec":    ("m1_k11008_n4096",   11008,  4096),
    "gate_up_dec": ("m1_k4096_n11008",    4096, 11008),
    "down_pre":    ("m256_k11008_n4096", 11008,  4096),
    "gate_up_pre": ("m256_k4096_n11008",  4096, 11008),
}
GROUP = 128

def f16(bits):  # u16 -> float
    return struct.unpack("<e", struct.pack("<H", bits))[0]

def to_f16(x):  # float -> f16 量化回 float
    return struct.unpack("<e", struct.pack("<e", x))[0]

def load_tensors(shape):
    tdir, K, N = SHAPES[shape]
    t = WK / "tensors" / tdir
    M = 1 if tdir.startswith("m1_") else 256
    A = list(struct.unpack("<{}f".format(M * K), (t / f"a_{M}x{K}_f32.bin").read_bytes()))
    bq = (t / f"bq_{K}x{N}_u4.bin").read_bytes()          # 1 byte / nibble
    G = K // GROUP
    sc = struct.unpack("<{}e".format(G * N), (t / f"scale_{G}x{N}_f16.bin").read_bytes())
    zp = (t / f"zp_{G}x{N}_u4.bin").read_bytes()          # 1 byte / nibble
    return A, bq, sc, zp, M, K, N

def golden_row0_cols(shape, tile):
    """8 个 SMC 的 golden hex -> 逻辑序 32 列（行0）。"""
    gdir = WK / "bundles" / shape / f"tile_{tile:04d}" / "golden"
    cols = [0.0] * 32
    for s in range(8):
        line = (gdir / f"smc_{s}/output_bank/bank6_final.hex").read_text().splitlines()[0]
        buf = bytes.fromhex(line.strip())[::-1]           # MSB-first -> LE
        for n in range(4):
            cols[4 * s + (3 - n)] = f16(struct.unpack_from("<H", buf, 4 * n)[0])
    return cols

def recompute_row0(A, bq, sc, zp, K, N, col_base, a_f16):
    a = A[:K]
    if a_f16:
        a = [to_f16(x) for x in a]
    out = []
    for c in range(col_base, col_base + 32):
        acc = 0.0
        for g in range(K // GROUP):
            sv = sc[g * N + c]
            zv = zp[g * N + c]
            base = g * GROUP
            for k in range(base, base + GROUP):
                acc += a[k] * (bq[k * N + c] - zv) * sv
        out.append(acc)
    return out

def check(shape, tile):
    A, bq, sc, zp, M, K, N = load_tensors(shape)
    got = golden_row0_cols(shape, tile)
    best = None
    for a_f16 in (True, False):
        exp = recompute_row0(A, bq, sc, zp, K, N, 32 * tile, a_f16)
        errs = [abs(g - e) for g, e in zip(got, exp)]
        rels = [e / max(abs(x), 1e-6) for e, x in zip(errs, exp)]
        tag = "A->f16" if a_f16 else "A f32"
        print(f"[{shape} tile={tile} col_base={32*tile} row0 M={M}] {tag}: "
              f"max_abs={max(errs):.5f} max_rel={max(rels):.2e}")
        if best is None or max(rels) < best[0]:
            best = (max(rels), tag, got, exp)
    ok = best[0] < 2e-3
    print(f"    -> best={best[1]} max_rel={best[0]:.2e} {'MATCH' if ok else 'MISMATCH'}")
    if not ok:
        rels = sorted(((abs(g-e)/max(abs(e),1e-6), i, g, e) for i,(g,e) in enumerate(zip(best[2],best[3]))), reverse=True)
        for r, i, g, e in rels[:5]:
            print(f"    col {32*tile+i}: golden={g:.6f} recompute={e:.6f} rel={r:.2e}")
    return ok

if __name__ == "__main__":
    cases = [("down_dec", 5), ("down_dec", 127),
             ("gate_up_dec", 7), ("gate_up_dec", 343),
             ("down_pre", 5), ("gate_up_pre", 100)]
    results = [check(s, t) for s, t in cases]
    print("ALL_MATCH" if all(results) else "SOME_MISMATCH")
    sys.exit(0 if all(results) else 1)
