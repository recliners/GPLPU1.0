#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lnorm_weight (RMSNorm 权重乘, aten::mul, FP16) DDR 位级比对 vs llama2_7b return.bin。
驻留连续布局:一片 DDR = [input(M*256w) | other(weight 512w 一份) | output(M*256w)]。

tile = 半行 = 2048 fp16 = 256 word;global tile gt = base + smc*M + j;
  row = gt//2, col = gt%2;golden = return[row*4096 + col*2048 : +2048]。
output 区 word 基址 = M*256 + 512;tile j 输出 @ (out_base_w + j*256),读 256 word = 2048 fp16。

用法: verify_lnw_hbm.py SNAP_DIR BASE M NUM_SMC TOTAL_TILES RETURN_BIN TILE_LOG SIM_INDEX
"""
import os
import sys
import numpy as np

WORDS_PER_TILE      = 256
FP16_PER_TILE       = WORDS_PER_TILE * 8     # 2048
DIM                 = 4096
TILES_PER_ROW       = 2
OTHER_REGION_WORDS  = 512


def load_hex_fp16(path):
    rows = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if len(ln) == 32:
                rows.append(np.frombuffer(bytes.fromhex(ln)[::-1], dtype="<f2"))
    return np.concatenate(rows) if rows else np.zeros(0, np.float16)


def main():
    if len(sys.argv) < 9:
        print("用法: verify_lnw_hbm.py SNAP_DIR BASE M NUM_SMC TOTAL_TILES RETURN_BIN TILE_LOG SIM_INDEX")
        return 2
    snap_dir    = sys.argv[1]
    base        = int(sys.argv[2])
    M           = int(sys.argv[3])
    num_smc     = int(sys.argv[4])
    total_tiles = int(sys.argv[5])
    ret_path    = sys.argv[6]
    tlog        = sys.argv[7]
    sim_idx     = int(sys.argv[8])

    out_base_w = M * WORDS_PER_TILE + OTHER_REGION_WORDS
    ret = np.memmap(ret_path, dtype="<f2", mode="r")

    n_pass = n_fail = 0
    tot_exact = tot_bad = tot_elems = 0
    with open(tlog, "a") as lg:
        lg.write("# ===== SIM %d base_tile=%d (gt %d..%d) =====\n"
                 % (sim_idx, base, base, base + num_smc * M - 1))
        for s in range(num_smc):
            p = os.path.join(snap_dir, "base%d_smc%d.hex" % (base, s))
            if not os.path.exists(p):
                print("[verify] 缺快照: %s" % p)
                return 2
            hbm = load_hex_fp16(p)
            for j in range(M):
                gt = base + s * M + j
                if gt >= total_tiles:
                    continue
                row = gt // TILES_PER_ROW
                col = gt % TILES_PER_ROW
                elem0 = row * DIM + col * FP16_PER_TILE
                fp0 = (out_base_w + j * WORDS_PER_TILE) * 8
                rtl = np.asarray(hbm[fp0:fp0 + FP16_PER_TILE], dtype=np.float16)
                gold = np.asarray(ret[elem0:elem0 + FP16_PER_TILE], dtype=np.float16)
                n = min(len(rtl), len(gold))
                bad = int(np.count_nonzero(rtl[:n].view(np.uint16) != gold[:n].view(np.uint16)))
                exact = n - bad
                status = "PASS" if bad == 0 else "FAIL"
                lg.write("tile=%5d smc=%d j=%3d row=%5d col=%d base=%5d elems=%d exact=%d bad=%d %s\n"
                         % (gt, s, j, row, col, base, n, exact, bad, status))
                if bad == 0:
                    n_pass += 1
                else:
                    n_fail += 1
                tot_exact += exact
                tot_bad += bad
                tot_elems += n

    print("[verify] base_tile=%d M=%d elems=%d  tiles: PASS=%d FAIL=%d" % (base, M, tot_elems, n_pass, n_fail))
    print("[verify] exact=%d  bad=%d" % (tot_exact, tot_bad))
    if tot_bad == 0:
        print("[verify] PASS (exact 全部一致)")
        return 0
    print("[verify] FAIL (bad=%d)" % tot_bad)
    return 1


if __name__ == "__main__":
    sys.exit(main())
