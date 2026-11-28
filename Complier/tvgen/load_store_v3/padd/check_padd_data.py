#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
padd 数据独立核对：不读 golden 文件，直接从 HBM 输入镜像重算期望输出，
逐 word 检查 DDR dump 与 UR bank dump。

检查项（每 SMC）：
  1. DDR in0/in1 区 == 输入镜像对应区（确认 RTL 读到的是我生成的数据）
  2. DDR out 区 == fp16(in0 + in1)（广播任务按周期取模），bit 级精确
  3. UR bank0 == in0 末 tile；UR bank1 == in1 末 tile 段；
     UR bank3 == out 末 tile == fp16(bank0 + bank1)
  4. pad 区（任务3/4）：输入镜像 pad 段全零

用法: check_padd_data.py <case_dir> <dumps_dir> <task> [tiles_per_smc]
  task: 1=广播cycle8192  2=elementwise  3=广播cycle32复制  4=elementwise
"""
import json
import os
import sys

import numpy as np

WORD = 16
IN0_BASE, IN1_BASE, OUT_BASE = 0x0, 0x40000, 0x80000
IN0_LINE, IN1_LINE, OUT_LINE = IN0_BASE // WORD, IN1_BASE // WORD, OUT_BASE // WORD


def read_hex(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def words_to_f16(lines):
    """hex 行列表 -> (n_words, 8) uint16 视图 + float16 值"""
    buf = bytes.fromhex("".join(lines))          # 每行 byte[15] 在前 -> 反转回内存序
    mem = bytearray()
    for i in range(0, len(buf), 16):
        mem += buf[i:i + 16][::-1]
    bits = np.frombuffer(bytes(mem), dtype="<u2").reshape(-1, 8)
    return bits, bits.view(np.float16)


def f16_add_bits(a_bits, b_bits):
    s = a_bits.view(np.float16).astype(np.float32) + b_bits.view(np.float16).astype(np.float32)
    return s.astype(np.float16).view("<u2")


def main():
    case, dumps, task = sys.argv[1], sys.argv[2], int(sys.argv[3])
    with open(os.path.join(case, "meta_v3.json")) as f:
        meta = json.load(f)
    nsmc, out_words = meta["num_smc"], meta["out_words"]
    tiles = out_words // 256
    cycle = {1: 8192, 3: 32}.get(task, 0)          # in1 广播周期（word）
    real_words = {3: 128, 4: 64}.get(task, None)   # 每 SMC 真实 word 数（其余为 pad）

    nfail = 0
    for smc in range(nsmc):
        tag = "smc_%d" % smc
        init = read_hex(os.path.join(case, "hbm_init", "memory_init%d.hex" % (smc + 1)))
        hbm = read_hex(os.path.join(dumps, tag, "hbm_result_%s.hex" % tag))
        urb = {b: read_hex(os.path.join(dumps, tag, "ur_result_%s_bank%d.hex" % (tag, b)))
               for b in (0, 1, 3)}

        # ---- 1. DDR 输入区 == 镜像 ----
        in1_region = {1: cycle, 3: 256}.get(task, out_words) if cycle else out_words
        for name, line, nw in (("in0", IN0_LINE, out_words),
                               ("in1", IN1_LINE, in1_region)):
            if init[line:line + nw] != hbm[line:line + nw]:
                print("[%s] FAIL DDR %s 区与输入镜像不一致" % (tag, name)); nfail += 1

        in0_bits, _ = words_to_f16(hbm[IN0_LINE:IN0_LINE + out_words])
        if cycle:
            nw_in1 = {1: cycle, 3: 256}[task]
            in1_raw, _ = words_to_f16(hbm[IN1_LINE:IN1_LINE + nw_in1])
            # tile 内顺序读: 每 tile 基址 (j*256)%cycle, 窗口 256
            in1_bits = np.concatenate([in1_raw[(j * 256) % cycle: (j * 256) % cycle + 256]
                                       for j in range(tiles)], axis=0)
        else:
            in1_bits, _ = words_to_f16(hbm[IN1_LINE:IN1_LINE + out_words])

        # ---- 2. DDR out == fp16(in0+in1) ----
        out_bits, _ = words_to_f16(hbm[OUT_LINE:OUT_LINE + out_words])
        expect = f16_add_bits(in0_bits, in1_bits)
        bad = np.argwhere(out_bits != expect)
        if len(bad):
            w, e = bad[0]
            print("[%s] FAIL DDR out @word %d lane %d: got 0x%04x want 0x%04x (in0=0x%04x in1=0x%04x)"
                  % (tag, w, e, out_bits[w, e], expect[w, e], in0_bits[w, e], in1_bits[w, e]))
            nfail += 1

        # ---- 3. UR bank 内容 ----
        t0 = (tiles - 1) * 256                       # 末 tile 起点
        checks = [("bank0", urb[0], in0_bits[t0:t0 + 256]),
                  ("bank1", urb[1], in1_bits[t0:t0 + 256]),
                  ("bank3", urb[3], expect[t0:t0 + 256])]
        for name, ur_lines, want in checks:
            ur_bits, _ = words_to_f16(ur_lines[:256])
            if ur_bits.shape != want.shape or np.any(ur_bits != want):
                print("[%s] FAIL UR %s != 期望末 tile" % (tag, name)); nfail += 1
        # bank3 == fp16(bank0 + bank1) 直接自洽
        b0, _ = words_to_f16(urb[0][:256]); b1, _ = words_to_f16(urb[1][:256])
        b3, _ = words_to_f16(urb[3][:256])
        if np.any(b3 != f16_add_bits(b0, b1)):
            print("[%s] FAIL UR bank3 != fp16(bank0+bank1)" % tag); nfail += 1

        # ---- 4. pad 区全零（任务3/4）----
        if real_words is not None:
            pad = init[IN0_LINE + real_words: IN0_LINE + out_words]
            if any(set(ln) != {"0"} for ln in pad):
                print("[%s] FAIL in0 pad 区非零" % tag); nfail += 1

        if nfail == 0 or smc == nsmc - 1:
            # 打印一个样例 word 供人工目检
            w = 0
            vals_in0 = in0_bits[w].view(np.float16)
            vals_in1 = in1_bits[w].view(np.float16)
            vals_out = out_bits[w].view(np.float16)
            print("[%s] 样例 word0: in0=%s" % (tag, np.array2string(vals_in0, precision=3)))
            print("[%s]           in1=%s" % (tag, np.array2string(vals_in1, precision=3)))
            print("[%s]           out=%s  (fp16 和 bit 级一致)" % (tag, np.array2string(vals_out, precision=3)))

    print("=" * 50)
    print("CHECK %s: %s (task=%d, %d SMC, out_words=%d/SMC)"
          % ("RESULT", "ALL PASS" if nfail == 0 else "FAIL=%d" % nfail, task, nsmc, out_words))
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
