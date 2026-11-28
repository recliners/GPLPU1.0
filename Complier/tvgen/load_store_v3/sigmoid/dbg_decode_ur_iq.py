#!/usr/bin/env python3
"""Decode ur_r*/ur_w* IQ files from stage_1, list each scheduled op's bank/addr.

ur_read_code:  1 | (bank<<1) | (addr<<4) | (smc_id_en<<12)         [32 bit]
ur_write_code: 1 | (bank<<1) | (addr<<4) | (wbe<<12) | (smc<<28)   [33 bit]

Each .hex file holds one inst per line (up to IQ_BITS wide).
The IQ body contains multiple (code, ...) sched entries emitted by
op::exp_iq::emit_exp_embed_iq; the 32/33-bit ur code is embedded in the IQ body
at some shift depending on IQ width.
"""
import sys, os


def bits(x, hi, lo):
    return (x >> lo) & ((1 << (hi - lo + 1)) - 1)


def decode_ur_read(code32):
    return {
        'vld':       bits(code32, 0, 0),
        'bank':      bits(code32, 3, 1),
        'addr':      bits(code32, 11, 4),
        'smc_id_en': bits(code32, 16, 12),
    }


def decode_ur_write(code33):
    return {
        'vld':       bits(code33, 0, 0),
        'bank':      bits(code33, 3, 1),
        'addr':      bits(code33, 11, 4),
        'wbe':       bits(code33, 27, 12),
        'smc_id_en': bits(code33, 32, 28),
    }


def main():
    for path in sys.argv[1:]:
        name = os.path.basename(path)
        is_write = 'ur_w' in name or 'ur-w' in name
        is_read  = 'ur_r' in name or 'ur-r' in name
        print(f'=== {path} ({"W" if is_write else "R" if is_read else "?"})')
        for i, line in enumerate(open(path)):
            line = line.strip()
            if not line:
                continue
            code = int(line, 16)
            if is_write:
                d = decode_ur_write(code)
            elif is_read:
                d = decode_ur_read(code)
            else:
                continue
            print(f'  inst[{i}] ' + '  '.join(f'{k}=0x{v:X}' for k,v in d.items()))
        print()


if __name__ == '__main__':
    main()
