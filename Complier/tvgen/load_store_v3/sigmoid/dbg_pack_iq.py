#!/usr/bin/env python3
"""Decode packed per-channel IQ hex with the 41-bit header layout from exp_iq_utils.h.

Usage: dbg_pack_iq.py <iq_ur-XX.hex> [read|write]
Header (high bits above code_bits=32):
  [5:0]  inc_embed mask
  [9:6]  inc
  [12:10] dly
  [19:13] cond
  [29:20] loops
  [35:30] embed_end
  [38:36] embed
  [39]    jump
  [40]    vld
UR read code  (32b): bit0 vld | [3:1] bank | [11:4] addr | [15:12] smc
UR write code (32b): bit0 vld | [3:1] bank | [11:4] addr | [27:12] wbe | [31:28] smc
"""
import sys

HDR_BITS = 41

def decode(path, kind):
    code_bits = 16 if kind == "read" else 32
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip()]
    print(f"== {path} ({len(lines)} instrs, kind={kind}, code_bits={code_bits}) ==")
    for i, l in enumerate(lines):
        l = l.replace("0x", "").replace(" ", "")
        total = int(l, 16)
        code = total & ((1 << code_bits) - 1)
        hdr = total >> code_bits
        inc_embed = hdr & 0x3F
        inc = (hdr >> 6) & 0xF
        dly = (hdr >> 10) & 0x7
        cond = (hdr >> 13) & 0x7F
        loops = (hdr >> 20) & 0x3FF
        embed_end = (hdr >> 30) & 0x3F
        embed = (hdr >> 36) & 0x7
        jump = (hdr >> 39) & 0x1
        vld = (hdr >> 40) & 0x1
        cvld = code & 1
        bank = (code >> 1) & 0x7
        addr = (code >> 4) & 0xFF
        if kind == "read":
            extra = f"smc={(code >> 12) & 0xF}"
        else:
            extra = f"wbe=0x{(code >> 12) & 0xFFFF:04x} smc={(code >> 28) & 0xF}"
        print(f"[{i:2d}] vld={vld} code_vld={cvld} embed={embed} end=0x{embed_end:02x} "
              f"loops={loops} dly={dly} inc={inc} incEmb=0x{inc_embed:02x} jump={jump} "
              f"| bank={bank} addr={addr} {extra}")

if __name__ == "__main__":
    decode(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "read")
