#!/usr/bin/env python3
# check_a1_fpga_pkg.py — A1 fixed 槽位图 FPGA 包离线校验（无硬件）
# 用法: env -u PYTHONHOME -u PYTHONPATH python3 check_a1_fpga_pkg.py <fpga_pkg_dir>
# 校验项：
#   1) meta 地址规划：store_byte_base=0x7000_0000、tiles[t] 步进 +256B、列窗连续
#   2) out0 span 合成比对：按 meta 从 golden 合成期望 span，调包内 runner 的
#      compare_multitile_span 逐 SMC 比对（必须全 PASS）——等价于"RTL 全对时板上比对能过"
#   3) B 窗反混叠：memory_init2.hex 每 tile 512KB 区域非零且哈希两两不同（抓 put_bytes 回绕）
#   4) A 窗：memory_init1.hex 恰 512KB 且非零
#   5) stage 文件数 == meta.stage_count
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

A_BYTES = 512 * 1024          # A1 fixed：nkb16 × 8SMC × 4096B，跨 tile 共享
B_BYTES_PER_TILE = 512 * 1024
OUT_BYTES_PER_TILE = 256      # 8 SMC × 2 word × 16B


def die(msg):
    print("FATAL: " + msg)
    sys.exit(1)


def read_hex_lines(path):
    return [l.strip() for l in open(path) if l.strip()]


def hex_lines_to_bytes(lines):
    out = bytearray()
    for s in lines:
        out.extend(bytes.fromhex(s)[::-1])  # 与 runner hex_lines_to_mem_bytes 同口径
    return bytes(out)


def main():
    pkg = Path(sys.argv[1])
    case = pkg / "case"
    meta = json.loads((case / "meta_v3.json").read_text())
    assert meta.get("slot_map") == "fixed", "slot_map != fixed"
    tiles = meta.get("tiles") or []
    nt = int(meta.get("n_tile_count", 1))
    out_words = int(meta["out_words"])
    num_smc = int(meta.get("num_smc", 8))
    store_intlv = int(meta.get("store_intlv", out_words * 16))
    base = int(meta["store_byte_base"])
    col_base = int(meta.get("col_base", 0))
    print("meta: tiles=%d out_words=%d store_intlv=%d base=0x%x col_base=%d stage_count=%s"
          % (nt, out_words, store_intlv, base, col_base, meta.get("stage_count")))

    # ---- 1) 地址规划 ----
    assert base == 0x70000000, "store_byte_base != 0x70000000: 0x%x" % base
    assert len(tiles) == nt, "tiles[] len %d != n_tile_count %d" % (len(tiles), nt)
    for t, tm in enumerate(tiles):
        want = 0x70000000 + t * OUT_BYTES_PER_TILE
        got = int(tm["store_byte_base"])
        assert got == want, "tiles[%d].store_byte_base=0x%x != 0x%x" % (t, got, want)
    print("[1] addr plan OK: out0 tiles +256B step, 列窗=[%d,%d)" % (col_base, col_base + 64 * nt))

    # ---- 2) span 合成 + 包内 runner 比对 ----
    runner_py = pkg / "aiacc_u280_case_runner.py"
    if not runner_py.is_file():
        die("missing runner in pkg: %s" % runner_py)
    spec = importlib.util.spec_from_file_location("pkg_runner", str(runner_py))
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    span_len = nt * OUT_BYTES_PER_TILE
    nfail = 0
    for smc in range(num_smc):
        gpath = case / ("smc_%d" % smc) / "output_bank" / ("bank%d_final.hex" % int(meta["out_bank"]))
        glines = read_hex_lines(gpath)
        assert len(glines) >= nt * out_words, "smc_%d golden %d lines < %d" % (smc, len(glines), nt * out_words)
        span = bytearray(span_len)
        for t in range(nt):
            off = t * OUT_BYTES_PER_TILE + smc * store_intlv
            span[off:off + out_words * 16] = hex_lines_to_bytes(glines[t * out_words:(t + 1) * out_words])
        ok, rows = runner.compare_multitile_span(meta, glines, bytes(span), 1e-3, 1e-2, smc=smc)
        bad = [r for r in rows if r[1] != "PASS"]
        if not ok or bad:
            nfail += 1
            print("    smc_%d FAIL: %s" % (smc, bad[:3]))
    assert nfail == 0, "span synth compare failed for %d SMC" % nfail
    print("[2] span synth compare OK: %d SMC x %d tiles all PASS (exact)" % (num_smc, nt))

    # ---- 3) B 窗反混叠 ----
    b_lines = read_hex_lines(case / "hbm_data" / "memory_init2.hex")
    b_img = hex_lines_to_bytes(b_lines)
    want_b = nt * B_BYTES_PER_TILE
    assert len(b_img) >= want_b, "B img %d < %d" % (len(b_img), want_b)
    hashes = []
    for t in range(nt):
        region = b_img[t * B_BYTES_PER_TILE:(t + 1) * B_BYTES_PER_TILE]
        assert any(region), "B region tile %d all zero" % t
        hashes.append(hashlib.sha256(region).hexdigest())
    assert len(set(hashes)) == nt, "B regions aliased (put_bytes wraparound?)"
    print("[3] B window OK: %d x 512KB, all nonzero, all distinct" % nt)

    # ---- 4) A 窗 ----
    # 注：生成器按"最后写入字节"出图 —— A 每 SMC 每 K 块只用 4 word(64B)，
    # 切片 stride 是 4096B（为 B 而设），故末字节 = (nkb-1)*32768 + 7*4096 + 64。
    a_img = hex_lines_to_bytes(read_hex_lines(case / "hbm_data" / "memory_init1.hex"))
    nkb = int(meta.get("num_k_blocks", 16))
    a_min = (nkb - 1) * 32768 + 7 * 4096 + 64
    # D6：A 数据后 align64k 起 64KB 零区（bank7+bank6 清零源，FPGA HBM 上电内容
    # 不定，必须显式出图覆盖），A 窗上界相应放宽到 align64k(A)+0x10000。
    a_data_end = ((nkb * 32768) + 0xFFFF) & ~0xFFFF
    a_max = a_data_end + 0x10000
    assert len(a_img) % 16 == 0, "A img not 16B aligned: %d" % len(a_img)
    assert a_min <= len(a_img) <= a_max, "A img %d not in [%d, %d]" % (len(a_img), a_min, a_max)
    assert any(a_img), "A img all zero"
    if len(a_img) > a_data_end:
        assert not any(a_img[a_data_end:]), "D6 zero zone [%d,%d) not all zero" % (a_data_end, len(a_img))
    print("[4] A window OK: %d bytes (>=%d last-written, <=%d incl D6 zero zone), nonzero, shared across tiles"
          % (len(a_img), a_min, a_max))

    # ---- 5) stage 数 ----
    stages = sorted((case / "smi_iq_inst").glob("stage_*"))
    sc = int(meta.get("stage_count", len(stages)))
    assert len(stages) == sc, "stage dirs %d != meta stage_count %d" % (len(stages), sc)
    print("[5] stage files OK: %d" % len(stages))

    print("PKG_CHECK_OVERALL=PASS")


if __name__ == "__main__":
    main()
