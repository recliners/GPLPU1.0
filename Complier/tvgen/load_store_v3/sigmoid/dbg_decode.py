#!/usr/bin/env python3
"""Decode LDB/LDBAXI/STB/STBAXI instructions from iq_inst_*.txt.

File format (see generate_data_list_coverage.py:_split_inst_to_beats):
  - header line: IQ_ID=.. IQ_BITS=.. AXI_BEAT_EN=0xMMMM,0xNNNN ...
  - INST lines: INST=%04X ADDR=%08X BEAT=%04X(16-bit byte-lane mask) DATA=%032X(128-bit)

DATA's byte lane i is valid iff BEAT bit i set. Concatenating valid lanes
(lane 0..15 in order, beat by beat) yields the inst's bytes little-endian.

Layouts (see iq/modules/{ldb,stb}_iq.{h,cpp} and op/common/lsu_emit):

  EMBED wrapper (wrap_iq_embed_*) — every LSU IQ file starts each inst with
  a 41-bit wrapper header:
    para_iq_vld[0] (=1)
    iq_id[5:1] (5b)  — 26=LDB, 27=LDBAXI, 24=STB, 25=STBAXI
    body_cycles[37:6] (32b, unused in LSU paths)
    outer_loops / outer_inc fields ... (see lsu_emit detail)

  LDB (IQ26, 56b payload after 41b header / 9b embed header):
    vld[0], ur_addr[15:1], ur_wr_line_cnt[23:16], line_byte_cnt[32:24](9b),
    line_stride[38:33], const[44:39], pre_fill[45], post_fill[46],
    inst_id[50:47], smc_id_en[55:51]

  LDBAXI (IQ27, 104b payload after 50b header):
    vld[0], first_byte_strb[4:1], last_byte_strb[8:5], brst[12:9],
    gr_base_addr[52:13](40b), gr_intlv_addr[92:53](40b),
    inst_id[96:93], smc_id_en[101:97], tid[103:102]

  STB (IQ24, 50b payload):
    vld[0], ur_addr[15:1], ur_rd_line_cnt[23:16], line_byte_cnt[32:24](9b),
    line_stride[38:33], inst_id[42:39], smc_id_en[47:43], tid[49:48]

  STBAXI (IQ25, 102b payload):
    vld[0], first_byte_strb[4:1], last_byte_strb[8:5], brst[12:9],
    gr_base_addr[52:13](40b), gr_intlv_addr[92:53](40b),
    inst_id[96:93], smc_id_en[101:97]
"""
import sys, re


def parse_file(path):
    header = {}
    insts = {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        if line.startswith('/'):
            for kv in line.split():
                if '=' in kv:
                    k, v = kv.split('=', 1)
                    header[k] = v
            continue
        m = re.match(r'INST=([0-9A-Fa-f]+)\s+ADDR=([0-9A-Fa-f]+)\s+BEAT=([0-9A-Fa-f]+)\s+DATA=([0-9A-Fa-f]+)', line)
        if not m:
            continue
        iid = int(m.group(1), 16)
        beat = int(m.group(3), 16)
        data = int(m.group(4), 16)
        insts.setdefault(iid, []).append((beat, data))
    return header, sorted(insts.items())


def reconstruct_inst_bytes(beats):
    val = 0
    shift = 0
    for be_mask, data in beats:
        for lane in range(16):
            if (be_mask >> lane) & 1:
                byte = (data >> (8 * lane)) & 0xFF
                val |= byte << shift
                shift += 8
    return val


def bits(x, hi, lo):
    return (x >> lo) & ((1 << (hi - lo + 1)) - 1)


# In lsu_emit.cpp:make_instruction, the header is placed in the MSB
# (byte idx = total_bytes - 1 - byte_from_lsb), so the CODE (LDB/STB/etc CRU)
# occupies bit 0 .. code_bits-1 of the integer. We decode code fields directly
# from bit 0 — no header shift needed.


def decode_ldb_payload(w):
    return [
        ('vld',            bits(w, 0,  0)),
        ('ur_addr',        bits(w, 15, 1)),
        ('ur_wr_line_cnt', bits(w, 23, 16)),
        ('line_byte_cnt',  bits(w, 32, 24)),
        ('line_stride',    bits(w, 38, 33)),
        ('const',          bits(w, 44, 39)),
        ('pre_fill',       bits(w, 45, 45)),
        ('post_fill',      bits(w, 46, 46)),
        ('inst_id',        bits(w, 50, 47)),
        ('smc_id_en',      bits(w, 55, 51)),
    ]


def decode_ldbaxi_payload(w):
    return [
        ('vld',             bits(w, 0,  0)),
        ('first_byte_strb', bits(w, 4,  1)),
        ('last_byte_strb',  bits(w, 8,  5)),
        ('brst',            bits(w, 12, 9)),
        ('gr_base_addr',    bits(w, 52, 13)),
        ('gr_intlv_addr',   bits(w, 92, 53)),
        ('inst_id',         bits(w, 96, 93)),
        ('smc_id_en',       bits(w, 101, 97)),
        ('tid',             bits(w, 103, 102)),
    ]


def decode_stb_payload(w):
    return [
        ('vld',            bits(w, 0,  0)),
        ('ur_addr',        bits(w, 15, 1)),
        ('ur_rd_line_cnt', bits(w, 23, 16)),
        ('line_byte_cnt',  bits(w, 32, 24)),
        ('line_stride',    bits(w, 38, 33)),
        ('inst_id',        bits(w, 42, 39)),
        ('smc_id_en',      bits(w, 47, 43)),
        ('tid',            bits(w, 49, 48)),
    ]


def decode_stbaxi_payload(w):
    return [
        ('vld',             bits(w, 0,  0)),
        ('first_byte_strb', bits(w, 4,  1)),
        ('last_byte_strb',  bits(w, 8,  5)),
        ('brst',            bits(w, 12, 9)),
        ('gr_base_addr',    bits(w, 52, 13)),
        ('gr_intlv_addr',   bits(w, 92, 53)),
        ('inst_id',         bits(w, 96, 93)),
        ('smc_id_en',       bits(w, 101, 97)),
    ]


def fmt(pairs):
    return '  '.join(f'{k}=0x{v:X}' for k, v in pairs)


def main():
    for path in sys.argv[1:]:
        header, insts = parse_file(path)
        print(f'=== {path}')
        print(f'  IQ_ID={header.get("IQ_ID")} IQ_BITS={header.get("IQ_BITS")} '
              f'BEAT_EN={header.get("AXI_BEAT_EN")} LINES={header.get("INST_LINES")}')
        iq_id = int(header.get('IQ_ID', '0'))
        for iid, beats in insts:
            w = reconstruct_inst_bytes(beats)
            if iq_id == 26:
                tag, d = 'LDB', decode_ldb_payload(w)
            elif iq_id == 27:
                tag, d = 'LDBAXI', decode_ldbaxi_payload(w)
            elif iq_id == 24:
                tag, d = 'STB', decode_stb_payload(w)
            elif iq_id == 25:
                tag, d = 'STBAXI', decode_stbaxi_payload(w)
            else:
                tag, d = f'IQ{iq_id}', [('raw', w)]
            print(f'  inst[{iid}] {tag}: {fmt(d)}')
        print()


if __name__ == '__main__':
    main()
