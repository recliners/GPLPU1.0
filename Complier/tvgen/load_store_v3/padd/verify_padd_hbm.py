#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
padd 独立 HBM 比对：out 区全量 word == golden_full。

对每个 SMC：
  golden  = smc_X/output_bank/golden_full.hex（out_words 行）
  DDR     = dumps/smc_X/hbm_result_smc_X.hex 自 store_byte_base 起的 out_words 行

用法: verify_padd_hbm.py <case_root> [dump_root]
退出码: 全过 0，否则 1。
"""
import json
import os
import sys


def read_hex_lines(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return [ln.strip().lower() for ln in f if ln.strip()]


def main():
    if len(sys.argv) < 2:
        print("用法: verify_padd_hbm.py <case_root> [dump_root]")
        return 2
    case = sys.argv[1]
    dump_root = sys.argv[2] if len(sys.argv) > 2 else case

    with open(os.path.join(case, "meta_v3.json")) as f:
        meta = json.load(f)
    num_smc = meta["num_smc"]
    out_words = meta["out_words"]
    store_line = meta["store_byte_base"] // meta["word_bytes"]

    npass = nfail = 0
    for smc in range(num_smc):
        golden = read_hex_lines(os.path.join(
            case, "smc_%d" % smc, "output_bank", "golden_full.hex"))
        hbm = read_hex_lines(os.path.join(
            dump_root, "smc_%d" % smc, "hbm_result_smc_%d.hex" % smc))
        if golden is None or hbm is None:
            print("[verify] smc_%d: FAIL (missing golden or hbm dump)" % smc)
            nfail += 1
            continue
        ddr_out = hbm[store_line:store_line + out_words]
        if len(ddr_out) < out_words:
            print("[verify] smc_%d: FAIL (hbm 行数不足: 需 %d 实 %d)"
                  % (smc, out_words, len(ddr_out)))
            nfail += 1
            continue
        bad = -1
        for i in range(out_words):
            if ddr_out[i] != golden[i]:
                bad = i
                break
        if bad < 0:
            print("[verify] smc_%d: PASS (%d words @line %d)" % (smc, out_words, store_line))
            npass += 1
        else:
            print("[verify] smc_%d: FAIL @word %d (golden=%s ddr=%s)"
                  % (smc, bad, golden[bad], ddr_out[bad]))
            nfail += 1
    print("[verify] Summary: pass=%d fail=%d (out_words=%d)" % (npass, nfail, out_words))
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
