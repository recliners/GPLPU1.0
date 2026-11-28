#!/usr/bin/env python3
"""Per-word host-truth table for sigmoid RTL-vs-golden debug.

Usage: dbg_truth_table.py <case_dir> <rtl_dumps_dir> [--smc N] [-w a b...]

  case_dir      : e.g. load_store_v3/sim/sigmoid/lcs/case     (has ../hbm_init and smc_*)
  rtl_dumps_dir : e.g. .../results.aiacc_ms.typ/dumps        (has smc_N/ur_result_smc_N_bankB.hex)

Each 32-bit input lane carries ONE fp16 in low half. 8 words x 4 lanes = 32 elems.
"""
import sys, os, struct
import numpy as np

def hexline_to_lanes(line):
    b = bytes.fromhex(line.strip())
    lanes = [int.from_bytes(b[i*4:(i+1)*4], 'big') for i in range(4)]
    lanes.reverse()  # file MSB chunk = lane3
    return lanes

def read_words(path, start, n):
    out = []
    with open(path) as f:
        for i, line in enumerate(f):
            if start <= i < start + n and line.strip():
                out.append(hexline_to_lanes(line))
    if len(out) != n:
        raise RuntimeError(f'{path}: want {n} words @line{start}, got {len(out)}')
    return out

def u2f(v): return struct.unpack('<f', struct.pack('<I', v & 0xFFFFFFFF))[0]
def h16(v): return np.array([v & 0xFFFF], dtype=np.uint16).view(np.float16)[0]

LOG2E = u2f(0x3FB8AA3B)

def main():
    case_dir, dumps_root = sys.argv[1], sys.argv[2]
    smc = 0
    if '--smc' in sys.argv: smc = int(sys.argv[sys.argv.index('--smc')+1])
    words = list(range(8))
    if '-w' in sys.argv:
        i = sys.argv.index('-w'); j = i + 1
        words = []
        while j < len(sys.argv) and sys.argv[j][0].isdigit():
            words.append(int(sys.argv[j])); j += 1

    hbm = os.path.normpath(os.path.join(case_dir, '../hbm_init'))
    if not os.path.isdir(hbm):
        hbm = os.path.join(case_dir, 'hbm_init')
    iw = read_words(os.path.join(hbm, f'memory_init{smc+1}.hex'), 256, 8)
    golden = read_words(os.path.join(case_dir, f'smc_{smc}/output_bank/bank7_final.hex'), 0, 8)

    banks = {}
    for b in range(8):
        p = os.path.join(dumps_root, f'smc_{smc}/ur_result_smc_{smc}_bank{b}.hex')
        banks[b] = read_words(p, 0, b == 4 and 16 or (b == 1 and 13 or 8))

    print(f'smc={smc}')
    alllo_ok = allhi_ok = True
    for w in words:
        x = np.array([h16(v) for v in iw[w]], dtype=np.float64)
        u = -x
        fu = (u.astype(np.float32) * np.float32(LOG2E)).astype(np.float32).astype(np.float64)
        k = np.rint(fu * 2) / 2.0
        r = (fu - k)
        scale = 2.0 ** k
        emx = np.exp(u)
        denom = 1.0 + emx
        yref = 1.0 / denom
        yh = [int(np.array([np.float16(v)]).view(np.uint16)[0]) for v in yref]

        def rtl(b, idx): return banks[b][idx] if idx < len(banks[b]) else None
        g = golden[w]
        r7 = rtl(7, w)
        lo_g = [v & 0xFFFF for v in g]; hi_g = [v >> 16 for v in g]
        lo_r = [v & 0xFFFF for v in r7]; hi_r = [v >> 16 for v in r7]
        lo_ok = lo_g == lo_r; hi_ok = all(v == 0 for v in hi_r)
        alllo_ok &= lo_ok; allhi_ok &= hi_ok

        print(f'--- word{w} ---')
        print(f'  x      = {[f"{v:+.6g}" for v in x]}')
        print(f'  y_ref  = {[f"{v:.8g}" for v in yref]}   fp16={[f"0x{v:04x}" for v in yh]}')
        print(f'  exp r  = {[f"{v:+.8g}" for v in r]}   k={[f"{v:+.1f}" for v in k]}')
        print(f'  exp e^-x={[f"{v:.6g}" for v in emx]} scale={[f"{v:.6g}" for v in scale]}')
        print(f'  exp dnm={[f"{v:.6g}" for v in denom]} y={[f"{v:.8g}" for v in yref]}')
        print(f'  golden lo={[f"0x{v:04x}" for v in lo_g]} hi={[f"0x{v:04x}" for v in hi_g]}')
        print(f'  rtl b7 lo={[f"0x{v:04x}" for v in lo_r]} hi={[f"0x{v:04x}" for v in hi_r]} '
              f'lo:{"OK" if lo_ok else "**MISMATCH**"} hi:{"OK" if hi_ok else "**NONZERO**"}')
        for b, idx, name in [(2, w, '-x'), (0, w, 'r'), (1, 5+w, 'scale'),
                             (3, w, 'e^-x'), (5, w, 'denom'), (6, w, 'y~')]:
            ln = rtl(b, idx)
            if ln is None: continue
            print(f'  rtl b{b}[{idx}] ({name:6s}) = {[f"{u2f(v):+.6g}" for v in ln]}')
    print(f'\nALL low16 {"OK" if alllo_ok else "MISMATCH"}; ALL high16 {"ZERO" if allhi_ok else "NONZERO"}')

if __name__ == '__main__':
    main()
