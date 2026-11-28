#!/usr/bin/env python3
"""Verify stage_0 (Load) correctness for sigmoid L-C-S.

Reads:
  - sim/sigmoid/lcs/meta_v3.json          (input segment layout)
  - sim/sigmoid/lcs/hbm_init/memory_init*.hex  (expected HBM contents after gen)
  - sim/sigmoid/lcs/results.aiacc_ms.typ/dumps/smc_N/ur_result_smc_N_bank*.hex
      (UR contents after stage_0+1+2 — we expect input banks to still match HBM
       where compute has not overwritten them)

Check:
  For each (input_name -> bank) mapping:
    coeff  -> bank1 (5 words)
    input  -> bank2 (wc words)
    negone -> bank7 (2 words)
    other  -> bank4 (14 words)
  Compare HBM bytes vs UR bytes word-by-word; report mismatches.

Note: bank2 (input) is overwritten by Phase0 FPMUL. So exact match is only
expected for bank1/4/7; bank2 will differ after stage_1 runs.

Usage:
  python3 dbg_check_stage0.py [--smc 0] [--case-root <lcs>] [--strict]

  --case-root  defaults to 1_ip/GPLPU/v1.0/2_verification/aiacc/testbench/sim/sigmoid/lcs
  --strict     treat bank2 mismatch as failure (use if you want to verify LDB only,
               i.e. run with a build that skips stage_1 or with only stage_0 IQ)
"""
import argparse, json, os, struct, sys


BANK_FOR_INPUT = {'coeff': 1, 'input': 2, 'negone': 7, 'other': 4}
WORD_BYTES = 16


def parse_hex_line(line):
    """hex line高位在前, mem 低位在前 (verify_ddr_v3.py:line_to_mem)."""
    return bytes.fromhex(line.strip())[::-1]


def read_hex_words(path):
    """Return list of bytes objects (each 16 bytes, mem order)."""
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(parse_hex_line(line))
    return out


def lanes_u32(mem16):
    return struct.unpack('<4I', mem16)


def check_bank(name, bank, wc, ur_words, hbm_bytes, byte_base, mismatches):
    """Expected UR bank[k] word[i] = HBM[byte_base + i*16 .. +16]."""
    for i in range(wc):
        off = byte_base + i * WORD_BYTES
        expected = bytes(hbm_bytes[off:off + WORD_BYTES])
        if i >= len(ur_words):
            mismatches.append(f'bank{bank} word{i}: UR has only {len(ur_words)} words')
            continue
        actual = ur_words[i]
        if actual != expected:
            el = ' '.join(f'{v:08x}' for v in lanes_u32(expected))
            al = ' '.join(f'{v:08x}' for v in lanes_u32(actual))
            mismatches.append(f'{name}:bank{bank} word{i}: expected=[{el}] got=[{al}]')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smc', type=int, default=0)
    ap.add_argument('--case-root',
                    default='1_ip/GPLPU/v1.0/2_verification/aiacc/testbench/sim/sigmoid/lcs')
    ap.add_argument('--strict', action='store_true',
                    help='also require bank2 (input) == HBM (i.e. run before stage_1)')
    args = ap.parse_args()

    case = args.case_root
    meta_p = os.path.join(case, 'meta_v3.json')
    hbm_dir = os.path.join(case, 'hbm_init')
    dump_dir = os.path.join(case, 'results.aiacc_ms.typ', 'dumps', f'smc_{args.smc}')

    meta = json.load(open(meta_p))
    inputs = meta['inputs']

    # Concatenate all memory_init*.hex files (they're per-bank DDR preload).
    # Actually each memory_initN.hex is the full HBM image for one SMC? Let's check.
    # In load_store_v3, memory_init*.hex are per-bank/regions. We just read the first
    # and treat it as the global HBM image for smc_X (multi-SMC share the same init).
    hbm_files = sorted(f for f in os.listdir(hbm_dir) if f.startswith('memory_init'))
    if not hbm_files:
        print(f'ERROR: no memory_init*.hex in {hbm_dir}', file=sys.stderr)
        sys.exit(2)

    # Read each file as a list of 16-byte words, then concatenate to a flat bytes
    # If multiple memory_initN.hex exist they may correspond to consecutive HBM ranges.
    hbm_bytes = bytearray()
    for fn in hbm_files:
        words = read_hex_words(os.path.join(hbm_dir, fn))
        for w in words:
            hbm_bytes.extend(w)

    print(f'HBM image size = {len(hbm_bytes)} bytes across {len(hbm_files)} file(s)')

    mismatches = []
    for inp in inputs:
        name = inp['name']
        wc = inp['words']
        byte_base = inp['byte_base']
        bank = BANK_FOR_INPUT.get(name)
        if bank is None:
            print(f'  skip unknown input {name}')
            continue
        ur_path = os.path.join(dump_dir, f'ur_result_smc_{args.smc}_bank{bank}.hex')
        if not os.path.exists(ur_path):
            mismatches.append(f'missing UR dump: {ur_path}')
            continue
        ur_words = read_hex_words(ur_path)
        n_before = len(mismatches)
        check_bank(name, bank, wc, ur_words, hbm_bytes, byte_base, mismatches)
        n_diff = len(mismatches) - n_before
        status = 'OK' if n_diff == 0 else f'{n_diff} mismatch(es)'
        print(f'  {name:8s} bank{bank} wc={wc:3d} base=0x{byte_base:x} -> {status}')

    if mismatches:
        print(f'\nFAIL ({len(mismatches)} mismatch lines):')
        for m in mismatches[:32]:
            print(f'  {m}')
        if len(mismatches) > 32:
            print(f'  ... and {len(mismatches)-32} more')
        sys.exit(1)
    print('\nPASS all input banks match HBM after stage_0.')


if __name__ == '__main__':
    main()
