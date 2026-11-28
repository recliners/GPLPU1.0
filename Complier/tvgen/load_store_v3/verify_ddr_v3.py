#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
load_store_v3 DDR 真比对：校验 store 写回 DDR 的数据 == golden。

对每个 SMC：
  - golden  = smc_X/output_bank/bank<out_bank>_final.hex 的前 out_words 行
  - DDR 实测 = smc_X/hbm_result_smc_X.hex 在 store_byte_base 落点处的 out_words 行
  - 逐 word(16 字节 hex token) 比较，全等才算通过。
"""
import json
import os
import struct
import sys

import numpy as np


def read_hex_lines(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return [ln.strip().lower() for ln in f if ln.strip()]


# ---- 16字节 hex 行 <-> 内存序字节 互转 ----
# write_hex_file 写的是 byte[15]..byte[0]（高位在前），故内存序 = 反转。
def line_to_mem(line):
    return bytes.fromhex(line)[::-1]          # mem[0..15] = 低地址在前


def mem_to_line(mem):
    return mem[::-1].hex()


def lanes_u32(line):
    return struct.unpack("<4I", line_to_mem(line))


def lanes_f32(line):
    return struct.unpack("<4f", line_to_mem(line))


def lanes_f16(line):
    return struct.unpack("<8e", line_to_mem(line))


def line_from_u32(l0, l1, l2, l3):
    return mem_to_line(struct.pack("<4I", l0, l1, l2, l3))


def line_from_f32(vals):
    return mem_to_line(struct.pack("<4f", *vals))


# ---- 独立 numpy 参考：返回与 golden 同形的 hex 行列表（仅 mul/bitwise_and）----
def numpy_reference(op, inputs_lines, out_words):
    name = op.lower()
    if name == "mul":
        inp = inputs_lines["input"]
        oth = inputs_lines["other"]
        ref = []
        for w in range(out_words):
            a = np.array(lanes_f32(inp[w]), dtype=np.float32)
            b = np.array(lanes_f32(oth[w]), dtype=np.float32)
            r = (a * b).astype(np.float32)
            bits = r.view(np.uint32).copy()
            ref.append(line_from_u32(int(bits[0]), int(bits[1]), int(bits[2]), int(bits[3])))
        return ref
    if name in ("bitwise_and", "bitwiseand"):
        inp = inputs_lines["input"]
        oth = inputs_lines["other"]
        scalar = lanes_u32(oth[0])            # 标量 word 的 4 个 int32 lane
        ref = []
        for w in range(out_words):
            il = lanes_u32(inp[w])
            r = [il[j] & scalar[j] for j in range(4)]  # lane 对应广播
            ref.append(line_from_u32(*r))
        return ref
    return None


def main():
    if len(sys.argv) < 2:
        print("用法: verify_ddr_v3.py <case_abs_dir> [dump_root]")
        return 2
    case = sys.argv[1]
    dump_root = sys.argv[2] if len(sys.argv) > 2 else case

    meta_path = os.path.join(case, "meta_v3.json")
    if not os.path.exists(meta_path):
        print("错误: 找不到 meta_v3.json: %s" % meta_path)
        return 2
    with open(meta_path) as f:
        meta = json.load(f)

    op = meta["op"]
    num_smc = meta["num_smc"]
    out_bank = meta["out_bank"]
    out_words = meta["out_words"]
    word_bytes = meta["word_bytes"]
    store_line = meta["store_byte_base"] // word_bytes
    meta_inputs = meta.get("inputs", [])
    has_ref = op.lower() in ("mul", "bitwise_and", "bitwiseand") and meta_inputs

    npass, nfail = 0, 0
    ref_pass, ref_fail = 0, 0
    dump_cache = {}   # f16 拼接 store：跨 SMC dump 按地址反查的缓存（ch -> lines）
    for smc in range(num_smc):
        smc_dir = os.path.join(case, "smc_%d" % smc)
        dump_smc_dir = os.path.join(dump_root, "smc_%d" % smc)
        # golden_file（可选 meta 键，相对 smc_dir）：多 tile 用例的全量 golden
        # 与 UR 比对用的 256 行 bank 镜像分离；缺省沿用 bank<out>_final.hex。
        golden_rel = meta.get("golden_file") or os.path.join("output_bank", "bank%d_final.hex" % out_bank)
        golden = read_hex_lines(os.path.join(smc_dir, golden_rel))
        hbm = read_hex_lines(os.path.join(dump_smc_dir, "hbm_result_smc_%d.hex" % smc))

        if golden is None:
            print("  smc_%d: FAIL  缺 golden(output_bank/bank%d_final.hex)" % (smc, out_bank))
            nfail += 1
            continue
        if hbm is None:
            print("  smc_%d: FAIL  缺 DDR dump(hbm_result_smc_%d.hex)" % (smc, smc))
            nfail += 1
            continue

        gold_out = golden[:out_words]
        # M=256 f16（D5 拼接 store）：SMC s 的第 k 个 2-word(32B) 块写在逻辑地址
        #   A = store_byte_base + s*gr_intlv_addr + k*256   （burst 间步进 256B）
        # 但 TB 的 8 个私有 1MB SRAM 是按"地址"路由而不是按发起 SMC：通道 = A[31:28]，
        # 行号 = A[19:0]/16（高位掩掉）。intlv=0x20 时全部地址 <1MB → 8 个 SMC 的数据
        # 都落在 dump 0（v4 阶梯1 实测：line 64+2s = smc_s 的 word0/1，+16/round）。
        # 因此必须按逻辑地址反查 dump，而不是读 smc 自己的 dump。
        if meta.get("out_dtype") == "f16":
            intlv = meta.get("gr_intlv_addr", 0)
            rounds = out_words // 2
            ddr_out = []
            short = False
            for k in range(rounds):
                addr = meta["store_byte_base"] + smc * intlv + k * 256
                ch = (addr >> 28) & 7
                ln = (addr & 0xFFFFF) // word_bytes
                if ch == smc:
                    seg_dump = hbm
                else:
                    seg_dump = dump_cache.get(ch)
                    if seg_dump is None:
                        seg_dump = read_hex_lines(os.path.join(
                            dump_root, "smc_%d" % ch, "hbm_result_smc_%d.hex" % ch))
                        dump_cache[ch] = seg_dump
                if seg_dump is None or len(seg_dump) < ln + 2:
                    short = True
                    break
                ddr_out += seg_dump[ln:ln + 2]
            if short:
                print("  smc_%d: FAIL  DDR 拼接块不足(round %d, 需 %d)"
                      % (smc, k, rounds))
                nfail += 1
                continue
        else:
            ddr_out = hbm[store_line:store_line + out_words]

        if len(ddr_out) < out_words:
            print("  smc_%d: FAIL  DDR 行数不足(需 %d, 实 %d) @line %d"
                  % (smc, out_words, len(ddr_out), store_line))
            nfail += 1
            continue

        bad = -1
        for i in range(out_words):
            if ddr_out[i] != gold_out[i]:
                bad = i
                break
        if bad < 0:
            print("  smc_%d: PASS  DDR==golden (%d words @line %d)" % (smc, out_words, store_line))
            npass += 1
        else:
            print("  smc_%d: FAIL  DDR≠golden @word %d (golden=%s ddr=%s)"
                  % (smc, bad, gold_out[bad], ddr_out[bad]))
            if meta.get("out_dtype") == "f16":
                # 字 r = 行对 (2r,2r+1)；字节组 n = 列 4s+(3−n)，低半字=行 2r，高半字=行 2r+1
                print("    [f16] golden lanes:", ["%.6g" % v for v in lanes_f16(gold_out[bad])])
                print("    [f16] ddr    lanes:", ["%.6g" % v for v in lanes_f16(ddr_out[bad])])
            nfail += 1

        # ---- 独立 numpy 二次校验（仅 mul / bitwise_and）----
        if has_ref:
            inputs_lines = {}
            ok_inputs = True
            for ip in meta_inputs:
                base_line = ip["byte_base"] // word_bytes
                seg = hbm[base_line:base_line + out_words]
                if len(seg) < out_words:
                    ok_inputs = False
                    break
                inputs_lines[ip["name"]] = seg
            if not ok_inputs:
                print("    [ref] smc_%d: SKIP  从 DDR dump 读输入不足" % smc)
                ref_fail += 1
                continue
            ref = numpy_reference(op, inputs_lines, out_words)
            rb_g, rb_d = -1, -1
            for i in range(out_words):
                if rb_g < 0 and ref[i] != gold_out[i]:
                    rb_g = i
                if rb_d < 0 and ref[i] != ddr_out[i]:
                    rb_d = i
            if rb_g < 0 and rb_d < 0:
                print("    [ref] smc_%d: PASS  numpy参考 == golden == DDR" % smc)
                ref_pass += 1
            else:
                if rb_g >= 0:
                    print("    [ref] smc_%d: FAIL  numpy≠golden @word %d (ref=%s golden=%s)"
                          % (smc, rb_g, ref[rb_g], gold_out[rb_g]))
                if rb_d >= 0:
                    print("    [ref] smc_%d: FAIL  numpy≠DDR @word %d (ref=%s ddr=%s)"
                          % (smc, rb_d, ref[rb_d], ddr_out[rb_d]))
                ref_fail += 1

    print("V3-DDR-VERIFY Summary: pass=%d fail=%d  (op=%s, store@line %d, %d words)"
          % (npass, nfail, op, store_line, out_words))
    if has_ref:
        print("V3-REF-VERIFY  Summary: pass=%d fail=%d  (numpy独立参考, 三方一致才PASS)"
              % (ref_pass, ref_fail))
    ok = (nfail == 0) and (not has_ref or ref_fail == 0)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
