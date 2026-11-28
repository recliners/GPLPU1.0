#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mul_case (MUL_CASE=1..7, FP16) HBM dump 位级比对 vs expected_tiles.bin。

驻留连续布局(与 gen_mul_lsu_case 生成侧 mul_case_meta.json 一致):
  [input(M*tile_words) | other(other_cycle*other_words) | output(M*tile_words)]
  tile j 输出 @ word (out_base_w + j*tile_words); 槽位序 = smc*M + j,
  全局 tile gt = base + smc*M + j (gt >= total_tiles 为空槽, 期望全零)。

用法: verify_mul_tiles.py SNAP_DIR BASE MUL_META MUL_EXPECTED TILE_LOG
"""
import json
import os
import sys
import numpy as np


def load_hex_bytes(path):
    # 16 字节/行, 行内 byte[15]..byte[0](高地址在前) → 内存序 = 逆序
    rows = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if len(ln) == 32:
                rows.append(bytes.fromhex(ln)[::-1])
    return b"".join(rows) if rows else b""


def main():
    if len(sys.argv) < 6:
        print("用法: verify_mul_tiles.py SNAP_DIR BASE MUL_META MUL_EXPECTED TILE_LOG")
        return 2
    snap_dir = sys.argv[1]
    base = int(sys.argv[2])
    meta_path = sys.argv[3]
    exp_path = sys.argv[4]
    tlog = sys.argv[5]

    with open(meta_path) as f:
        meta = json.load(f)
    tw = int(meta["tile_words"])
    M = int(meta["tiles_per_sim"])
    num_smc = int(meta["num_smc"])
    total_tiles = int(meta["total_tiles"])
    out_base_w = int(meta["out_base_w"])
    tile_bytes = tw * 16

    # 固定地址模式: 8 SMC 经共享交叉开关按绝对地址访问同一张全局图
    #   tile gt 输出 @ out_base + gt*tile_bytes (落点公式: idle 槽基址 + gt*区段长)
    # TB 的 bmc_ds2..ds9 各覆盖 1MB 全局窗口(base*_smc{w}.hex = 窗口 [wMB,(w+1)MB)),
    # 仿真小 case 全部落在窗口 0(=smc0 快照)。
    fixed = bool(meta.get("fixed_addr", False))
    out_base = 0
    _snap_cache = {}

    if fixed:
        ob = meta.get("out_base", "0x0")
        out_base = int(ob, 0) if isinstance(ob, str) else int(ob)

    def read_abs(a, n):
        # 绝对地址 a 读 n 字节, 跨 1MB 窗口自动选择对应 smc 快照
        w = a >> 20
        if w not in _snap_cache:
            p = os.path.join(snap_dir, "base%d_smc%d.hex" % (base, w))
            if not os.path.exists(p):
                return None
            _snap_cache[w] = np.frombuffer(load_hex_bytes(p), dtype=np.uint8)
        off = a - (w << 20)
        return _snap_cache[w][off:off + n]

    exp = np.fromfile(exp_path, dtype=np.uint8)
    slots = num_smc * M
    if exp.size < slots * tile_bytes:
        print("[verify] expected_tiles.bin 过小: %d < %d 字节"
              % (exp.size, slots * tile_bytes))
        return 2

    n_pass = n_fail = 0
    tot_exact = tot_bad = tot_bytes = 0
    with open(tlog, "a") as lg:
        lg.write("# ===== SIM %s base_tile=%d (gt %d..%d) mul_case%d %s fixed=%d =====\n"
                 % (meta.get("sim_index", "?"), base, base,
                    base + num_smc * M - 1, meta.get("case_id", 0),
                    meta.get("mode"), 1 if fixed else 0))
        for s in range(num_smc):
            hbm = None
            if not fixed:
                p = os.path.join(snap_dir, "base%d_smc%d.hex" % (base, s))
                if not os.path.exists(p):
                    print("[verify] 缺快照: %s" % p)
                    return 2
                hbm = np.frombuffer(load_hex_bytes(p), dtype=np.uint8)
            for j in range(M):
                gt = base + s * M + j
                if fixed:
                    # 固定地址: 输出在全局图 (out_base + gt*tile_bytes), TB 里
                    # 全局地址按 1MB 窗口路由到 bmc_ds(2+w) 的本地 RAM
                    a = out_base + gt * tile_bytes
                    rtl = read_abs(a, tile_bytes)
                    if rtl is None:
                        print("[verify] 缺快照: 窗口 %d (tile gt=%d @0x%x)"
                              % (a >> 20, gt, a))
                        return 2
                    b0 = a
                else:
                    b0 = (out_base_w + j * tw) * 16
                    rtl = hbm[b0:b0 + tile_bytes]
                want = exp[(s * M + j) * tile_bytes:(s * M + j + 1) * tile_bytes]
                n = min(len(rtl), len(want))
                # 缺失字节(快照截断)按 bad 计, 避免短读造成假 PASS
                bad = int(np.count_nonzero(rtl[:n] != want[:n])) + (tile_bytes - n)
                exact = n - int(np.count_nonzero(rtl[:n] != want[:n]))
                status = "PASS" if bad == 0 else "FAIL"
                lg.write("tile=%5d smc=%d j=%3d base=%5d bytes=%d exact=%d bad=%d %s\n"
                         % (gt, s, j, base, tile_bytes, exact, bad, status))
                if bad == 0:
                    n_pass += 1
                else:
                    n_fail += 1
                tot_exact += exact
                tot_bad += bad
                tot_bytes += tile_bytes

    print("[verify] base_tile=%d M=%d bytes=%d  tiles: PASS=%d FAIL=%d"
          % (base, M, tot_bytes, n_pass, n_fail))
    print("[verify] exact=%d  bad=%d" % (tot_exact, tot_bad))
    if tot_bad == 0:
        print("[verify] PASS (全部 tile 位级一致)")
        return 0
    print("[verify] FAIL (bad=%d)" % tot_bad)
    return 1


if __name__ == "__main__":
    sys.exit(main())
