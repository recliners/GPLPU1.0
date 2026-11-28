#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Verify cat resident HBM dump vs Llama2 return.bin (exact FP16).

Resident layout (tight pack, no per-tile A|B|Y interleave):
  [ A_region: M * 128w | B_region: M * 128w | Y_region: M * 256w ]
  tile j:
    A @ j*128*16
    B @ M*128*16 + j*128*16
    Y @ M*128*16 + M*128*16 + j*256*16

Global tile gt = token*2 + head_half (0|1), each half = 16 heads.

Usage:
  verify_cat_hbm.py SNAP_DIR BASE M NUM_SMC TOTAL_TILES RETURN_BIN TILE_LOG SIM_INDEX
"""
import os
import sys
import numpy as np

WORDS_A = 128
WORDS_B = 128
WORDS_Y = 256
FP16_PER_HALF_HEAD_TILE = 16 * 128  # 2048 fp16 = one Y tile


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
        print("用法: verify_cat_hbm.py SNAP_DIR BASE M NUM_SMC TOTAL RETURN_BIN TILE_LOG SIM_INDEX")
        return 2
    snap_dir = sys.argv[1]
    base = int(sys.argv[2])
    M = int(sys.argv[3])
    num_smc = int(sys.argv[4])
    total = int(sys.argv[5])
    ret_path = sys.argv[6]
    tlog = sys.argv[7]
    sim_idx = int(sys.argv[8])

    a_base_w = 0
    b_base_w = M * WORDS_A
    y_base_w = b_base_w + M * WORDS_B

    ret = np.memmap(ret_path, dtype="<f2", mode="r")
    n_pass = n_fail = 0
    tot_exact = tot_bad = tot_elems = 0

    with open(tlog, "a") as lg:
        lg.write("# ===== SIM %d base=%d M=%d (gt %d..) cat resident L-S =====\n"
                 % (sim_idx, base, M, base))
        for s in range(num_smc):
            p = os.path.join(snap_dir, "base%d_smc%d.hex" % (base, s))
            if not os.path.exists(p):
                alt = os.path.join(snap_dir, "hbm_result_smc_%d.hex" % s)
                p = alt if os.path.exists(alt) else p
            if not os.path.exists(p):
                print("[verify] 缺快照: %s" % p)
                return 2
            hbm = load_hex_fp16(p)
            for j in range(M):
                gt = base + s * M + j
                if gt >= total:
                    continue
                token = gt // 2
                head_base = (gt % 2) * 16
                gold_elems = []
                for h in range(16):
                    elem0 = ((token * 32) + (head_base + h)) * 128
                    gold_elems.append(ret[elem0:elem0 + 128])
                gold = np.concatenate(gold_elems).astype(np.float16)

                fp0 = (y_base_w + j * WORDS_Y) * 8
                rtl = np.asarray(hbm[fp0:fp0 + FP16_PER_HALF_HEAD_TILE], dtype=np.float16)
                n = min(len(rtl), len(gold))
                bad = int(np.count_nonzero(rtl[:n].view(np.uint16) != gold[:n].view(np.uint16)))
                exact = n - bad
                status = "PASS" if bad == 0 else "FAIL"
                lg.write("tile=%5d smc=%d j=%3d token=%5d head0=%2d elems=%d exact=%d bad=%d %s\n"
                         % (gt, s, j, token, head_base, n, exact, bad, status))
                if bad == 0:
                    n_pass += 1
                else:
                    n_fail += 1
                tot_exact += exact
                tot_bad += bad
                tot_elems += n

    print("[verify] resident base=%d M=%d y_base_w=%d elems=%d  tiles: PASS=%d FAIL=%d"
          % (base, M, y_base_w, tot_elems, n_pass, n_fail))
    print("[verify] exact=%d  bad=%d" % (tot_exact, tot_bad))
    if tot_bad == 0 and n_pass > 0:
        print("[verify] PASS (exact 全部一致)")
        return 0
    print("[verify] FAIL (bad=%d pass=%d)" % (tot_bad, n_pass))
    return 1


if __name__ == "__main__":
    sys.exit(main())
