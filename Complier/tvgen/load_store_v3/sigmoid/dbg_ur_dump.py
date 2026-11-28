#!/usr/bin/env python3
"""Dump UR bank contents (fp32 + fp16 view) from smsim ur_result hex files.

Usage:
  python3 dbg_ur_dump.py <hex_path> [-n WORDS] [--fp32|--fp16hi|--fp16lo|--fp16both]

hex file format (see verify_ddr_v3.py:line_to_mem):
  one 16-byte word per line, hex string 高位在前 (byte[15] first).
  memory order = reverse(bytes).
"""
import sys, struct, argparse


def parse_hex_line(line):
    b = bytes.fromhex(line.strip())
    mem = b[::-1]
    return struct.unpack('<4I', mem)


def f32(v):
    return struct.unpack('f', struct.pack('I', v))[0]


def f16(v):
    return struct.unpack('e', struct.pack('H', v & 0xFFFF))[0]


def f16h(v):
    return struct.unpack('e', struct.pack('H', (v >> 16) & 0xFFFF))[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('hex_path')
    p.add_argument('-n', type=int, default=8, help='words to show (default 8)')
    p.add_argument('--mode', choices=['fp32', 'fp16lo', 'fp16hi', 'raw'], default='fp32')
    args = p.parse_args()

    print(f'=== {args.hex_path} ({args.mode})')
    with open(args.hex_path) as f:
        for i, line in enumerate(f):
            if i >= args.n:
                break
            lanes = parse_hex_line(line)
            if args.mode == 'fp32':
                cells = [f'0x{v:08x}({f32(v):+.6g})' for v in lanes]
            elif args.mode == 'fp16lo':
                cells = [f'0x{v:08x}(f16lo={f16(v):+.6g})' for v in lanes]
            elif args.mode == 'fp16hi':
                cells = [f'0x{v:08x}(f16hi={f16h(v):+.6g})' for v in lanes]
            else:
                cells = [f'0x{v:08x}' for v in lanes]
            print(f'  word{i:3d}: ' + ' | '.join(cells))


if __name__ == '__main__':
    main()
