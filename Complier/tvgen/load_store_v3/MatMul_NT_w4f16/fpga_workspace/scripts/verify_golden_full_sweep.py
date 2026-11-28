#!/usr/bin/env python3
"""全量扫荡：4 shape × 全部 tile，行0 独立复算 vs bundle golden。"""
import struct, sys, time
from pathlib import Path

WK = Path("/home/wenyang.zhang/aiacc/ipset/1_ip/GPLPU/v1.0/3_tool/tvgen/load_store_v3/MatMul_NT_w4f16/fpga_workspace")
SHAPES = {
    "down_dec":    ("m1_k11008_n4096",   11008,  4096, 128),
    "gate_up_dec": ("m1_k4096_n11008",    4096, 11008, 344),
    "down_pre":    ("m256_k11008_n4096", 11008,  4096, 128),
    "gate_up_pre": ("m256_k4096_n11008",  4096, 11008, 344),
}
GROUP = 128

def f16(bits):
    return struct.unpack("<e", struct.pack("<H", bits))[0]

def to_f16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]

worst_rel, worst_where, n_fail = 0.0, None, 0
t0 = time.time()
for shape, (tdir, K, N, ntiles) in SHAPES.items():
    t = WK / "tensors" / tdir
    M = 1 if tdir.startswith("m1_") else 256
    A = [to_f16(x) for x in struct.unpack("<{}f".format(M * K), (t / f"a_{M}x{K}_f32.bin").read_bytes())[:K]]
    bq = (t / f"bq_{K}x{N}_u4.bin").read_bytes()
    G = K // GROUP
    sc = struct.unpack("<{}e".format(G * N), (t / f"scale_{G}x{N}_f16.bin").read_bytes())
    zp = (t / f"zp_{G}x{N}_u4.bin").read_bytes()
    for tile in range(ntiles):
        col_base = 32 * tile
        # golden 行0 的 32 列
        cols_g = [0.0] * 32
        gdir = WK / "bundles" / shape / f"tile_{tile:04d}" / "golden"
        for s in range(8):
            line = (gdir / f"smc_{s}/output_bank/bank6_final.hex").read_text().splitlines()[0]
            buf = bytes.fromhex(line.strip())[::-1]
            for n in range(4):
                cols_g[4 * s + (3 - n)] = f16(struct.unpack_from("<H", buf, 4 * n)[0])
        # 独立复算
        bad = False
        for ci, c in enumerate(range(col_base, col_base + 32)):
            acc = 0.0
            for g in range(G):
                sv = sc[g * N + c]; zv = zp[g * N + c]
                base = g * GROUP
                for k in range(base, base + GROUP):
                    acc += A[k] * (bq[k * N + c] - zv) * sv
            r = abs(cols_g[ci] - acc) / max(abs(acc), 1e-6)
            if r > worst_rel:
                worst_rel, worst_where = r, (shape, tile, c, cols_g[ci], acc)
            if r > 2e-3:
                bad = True
        if bad:
            n_fail += 1
            print(f"FAIL {shape} tile={tile}")
    print(f"[{shape}] {ntiles} tiles done, elapsed {time.time()-t0:.0f}s", flush=True)

print(f"SWEEP_DONE worst_rel={worst_rel:.3e} at {worst_where} fail_tiles={n_fail}")
print("ALL_944_MATCH" if n_fail == 0 else "SOME_MISMATCH")
