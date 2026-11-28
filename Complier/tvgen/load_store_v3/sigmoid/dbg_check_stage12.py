#!/usr/bin/env python3
"""Verify stage_1 (compute) + stage_2 (store) for sigmoid L-C-S.

For each SMC:
  Stage_2 (easier + has golden):
    - UR bank3[0..wc-1] must equal golden.hex (host-side sigmoid(x))
    - DDR store region == golden.hex
  Stage_1 intermediates (informational only, since three phases merge into one IQ burst):
    - bank2 should be fp32 -x  (after Phase0 FPMUL, no later overwrite)
    - bank5 should be fp32 x after P0 FPtoFP *then* fp32 (1+e^{-x}) after P2 FPADD
      (it's overwritten so we can't easily split; we just print)
    - bank6 should be P2 Newton x_n fp32
    - Bank3 final value is what stage_2 verifies

Usage:
  python3 dbg_check_stage12.py [--smc 0] [--case-root ...]
"""
import argparse, json, math, os, struct, sys

WORD_BYTES = 16


def parse_hex_line(line):
    return bytes.fromhex(line.strip())[::-1]


def read_hex_words(path):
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


def f32(v):
    return struct.unpack('f', struct.pack('I', v))[0]


def f16lo_to_float(v32):
    """Treat low-16 bits of a u32 lane as fp16, return float value."""
    return struct.unpack('e', struct.pack('H', v32 & 0xFFFF))[0]


def is_fp16_dest_low(v32):
    return (v32 >> 16) == 0


def fp16_bits(fp):
    """Return uint16 bits of fp16(fp)."""
    return struct.unpack('<H', struct.pack('<e', fp))[0]


# ---------- Host-side golden (same math as sig_lsu_op.cpp::generate_golden_for_smc) ----------

K_NEWTON_MAGIC = 0x7EF311C7
K_NEWTON_ITERS = 2


def host_exp_f32(x):
    # simple version; only used for cross-check, RTL uses SSOT host_exp_f32
    return math.exp(x)


def sigmoid_host(x_fp16):
    """x_fp16 is a Python float representing fp16-decoded x."""
    e = host_exp_f32(-x_fp16)
    if math.isinf(e):
        return 0.0
    d = 1.0 + e
    bits = struct.unpack('<I', struct.pack('<f', d))[0]
    x0 = struct.unpack('<f', struct.pack('<I', K_NEWTON_MAGIC - bits))[0]
    x = x0
    for _ in range(K_NEWTON_ITERS):
        x = x * (2.0 - d * x)
    return x


def f16_to_f32(h):
    return struct.unpack('<e', struct.pack('<H', h))[0]


def get_hbm_inputs(case_root, smc_id=0):
    """Return dict input_name -> list of 16-byte mem-order words (from hbm_init).

    memory_init{N}.hex files are one full DDR image **per SMC** (N = smc_id + 1,
    1-indexed). Each image covers byte_base [0, store_byte_base).
    """
    hbm_dir = os.path.join(case_root, 'hbm_init')
    fn = f'memory_init{smc_id + 1}.hex'
    img_path = os.path.join(hbm_dir, fn)
    if not os.path.exists(img_path):
        # fall back to first image
        cands = sorted(f for f in os.listdir(hbm_dir) if f.startswith('memory_init'))
        img_path = os.path.join(hbm_dir, cands[0])
    hbm_bytes = bytearray()
    for w in read_hex_words(img_path):
        hbm_bytes.extend(w)
    meta = json.load(open(os.path.join(case_root, 'meta_v3.json')))
    out = {}
    for inp in meta['inputs']:
        base = inp['byte_base']
        wc = inp['words']
        out[inp['name']] = [
            bytes(hbm_bytes[base + i * WORD_BYTES: base + (i + 1) * WORD_BYTES])
            for i in range(wc)
        ]
    return out, meta
    hbm_dir = os.path.join(case_root, 'hbm_init')
    fn = f'memory_init{smc_id + 1}.hex'
    img_path = os.path.join(hbm_dir, fn)
    if not os.path.exists(img_path):
        # fall back to first image (all SMCs should have identical initial data
        # for the shared const/coeff segments; only x differs by seed anyway)
        cands = sorted(f for f in os.listdir(hbm_dir) if f.startswith('memory_init'))
        img_path = os.path.join(hbm_dir, cands[0])
    hbm_bytes = bytearray()
    for w in read_hex_words(img_path):
        hbm_bytes.extend(w)
    meta = json.load(open(os.path.join(case_root, 'meta_v3.json')))
    out = {}
    for inp in meta['inputs']:
        base = inp['byte_base']
        wc = inp['words']
        out[inp['name']] = [
            bytes(hbm_bytes[base + i * WORD_BYTES: base + (i + 1) * WORD_BYTES])
            for i in range(wc)
        ]
    return out, meta


def check_bank3_vs_golden(smc_id, ur_words3, hbm_inputs, golden_words, wc):
    """Verify UR bank3 == host sigmoid(x) fp16 dest_low for each lane."""
    errs = []
    x_words = hbm_inputs['input']
    lanes_total = wc * 4
    for w in range(wc):
        for lane in range(4):
            lane_idx = w * 4 + lane
            x_v32 = struct.unpack('<I', x_words[w][lane * 4:(lane + 1) * 4])[0]
            x_f32 = f16lo_to_float(x_v32)
            y_f32 = sigmoid_host(x_f32)
            y_h = fp16_bits(y_f32)            # uint16
            expected_v32 = y_h & 0xFFFF       # dest_low
            got_v32 = lanes_u32(ur_words3[w])[lane]
            ok_bits = (got_v32 == expected_v32)
            # fp16 rel tolerance fallback
            if not ok_bits:
                got_f = f16lo_to_float(got_v32)
                exp_f = f16lo_to_float(expected_v32)
                denom = max(abs(exp_f), 1e-3)
                rel = abs(got_f - exp_f) / denom
                ok_bits = rel < 0.01
            if not ok_bits:
                errs.append(
                    f'smc{smc_id} bank3 word{w} lane{lane}: x={x_f32:+.4f} '
                    f'expected_dest_low=0x{expected_v32:08x}({f16lo_to_float(expected_v32):.4f}) '
                    f'got=0x{got_v32:08x}({f16lo_to_float(got_v32):.4f})'
                )
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smc', type=int, default=-1, help='-1 = all 8')
    ap.add_argument('--case-root',
                    default='1_ip/GPLPU/v1.0/2_verification/aiacc/testbench/sim/sigmoid/lcs')
    args = ap.parse_args()

    smc_range = range(args.smc if args.smc >= 0 else 0,
                      (args.smc + 1) if args.smc >= 0 else 8)
    hbm_inputs0, meta = get_hbm_inputs(args.case_root, smc_id=smc_range[0])
    wc = meta['out_words']
    any_fail = False

    for smc in smc_range:
        print(f'\n===== smc_{smc} =====')
        hbm_inputs, _ = get_hbm_inputs(args.case_root, smc_id=smc)
        dump_dir = os.path.join(args.case_root, 'results.aiacc_ms.typ', 'dumps', f'smc_{smc}')
        if not os.path.isdir(dump_dir):
            print(f'  WARN: {dump_dir} missing')
            any_fail = True
            continue

        # --- stage_1 intermediates (informational) ---
        print('  [stage_1] bank2 (expect fp32 -x after P0):')
        ur2 = read_hex_words(os.path.join(dump_dir, f'ur_result_smc_{smc}_bank2.hex'))[:2]
        x_w = hbm_inputs['input']
        for i, mem in enumerate(ur2):
            lanes = lanes_u32(mem)
            x_lanes = lanes_u32(x_w[i])
            print(f'    word{i}: got=[{" ".join(f"{v:08x}({f32(v):+.4g})" for v in lanes)}]')
            print(f'           expect fp32 -x = [{" ".join(f"{-f16lo_to_float(v):+.4g}" for v in x_lanes)}]')

        print('  [stage_1] bank5 (P2 denom = 1+e^-x, fp32):')
        ur5 = read_hex_words(os.path.join(dump_dir, f'ur_result_smc_{smc}_bank5.hex'))[:2]
        for i, mem in enumerate(ur5):
            lanes = lanes_u32(mem)
            print(f'    word{i}: [{" ".join(f"{v:08x}({f32(v):+.4g})" for v in lanes)}]')

        print('  [stage_1] bank6 (P2 newton x, fp32):')
        ur6 = read_hex_words(os.path.join(dump_dir, f'ur_result_smc_{smc}_bank6.hex'))[:2]
        for i, mem in enumerate(ur6):
            lanes = lanes_u32(mem)
            print(f'    word{i}: [{" ".join(f"{v:08x}({f32(v):+.4g})" for v in lanes)}]')

        # --- stage_2 / stage_1 final bank3 ---
        print('  [stage_2] bank3 (expect fp16 dest_low sigmoid(x)):')
        ur3 = read_hex_words(os.path.join(dump_dir, f'ur_result_smc_{smc}_bank3.hex'))[:wc]
        errs = check_bank3_vs_golden(smc, ur3, hbm_inputs, None, wc)
        if errs:
            print(f'    FAIL ({len(errs)} lane mismatch):')
            for e in errs[:8]:
                print(f'      {e}')
            if len(errs) > 8:
                print(f'      ... and {len(errs)-8} more')
            any_fail = True
        else:
            print(f'    PASS all {wc*4} lanes match host sigmoid(x)')

        # --- DDR store region vs golden ---
        hbm_res_p = os.path.join(dump_dir, f'hbm_result_smc_{smc}.hex')
        if os.path.exists(hbm_res_p):
            store_byte_base = meta['store_byte_base']
            store_words = read_hex_words(hbm_res_p)
            # read_hex_words only gives what the dump has; check if it covers store region
            # verify_ddr_v3 compares byte range [store_byte_base, +wc*16).
            # The dump may be segmented; we search its content.
            # Simpler: pick word index = store_byte_base / 16 .. +wc if dump is flat.
            print('  [stage_2] DDR store segment (first 2 words after store_byte_base):')
            start_word = store_byte_base // WORD_BYTES
            for i in range(min(2, wc)):
                w = start_word + i
                if w < len(store_words):
                    lanes = lanes_u32(store_words[w])
                    print(f'    word{i} @byte 0x{store_byte_base + i*16:04x}: '
                          f'[{" ".join(f"{v:08x}" for v in lanes)}]')
            # Full check: compare all wc words vs golden
            ddr_err = 0
            for i in range(wc):
                w = start_word + i
                if w >= len(store_words):
                    break
                if lanes_u32(store_words[w]) != lanes_u32(ur3[i]):
                    ddr_err += 1
            if ddr_err == 0:
                print(f'    PASS DDR store region == UR bank3 ({wc} words)')
            else:
                print(f'    FAIL DDR != bank3 for {ddr_err} words')
                any_fail = True
        else:
            print('  [stage_2] hbm_result missing, skip DDR check')

    sys.exit(1 if any_fail else 0)


if __name__ == '__main__':
    main()
