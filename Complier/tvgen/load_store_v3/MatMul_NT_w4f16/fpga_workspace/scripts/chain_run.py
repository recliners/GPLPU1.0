#!/usr/bin/env python3
"""chain_run.py — w4f16 链式推理 host 编排器（路线 C 正式版）。

链路：producer 板上跑（run_chain_produce.sh，逐 tile 验证 golden + 落 ordered dump）
  → repack：dumps 拼逻辑张量 → consumer A slot 镜像（布局公式 C0 已验）
  → build_consumer：生成 consumer 链式包（chained A + golden 按生成器语义重算，
    数学 bit-exact 性已被 1024 文件验证）
  → consumer 板上跑（run_n_tiles.sh）

用法:
  chain_run.py repack <dumps_dir|logical.bin> <consumer_shape> <out.hex>
  chain_run.py build_consumer <pkg_src> <dumps_dir|logical.bin> <consumer_shape> <outdir>
  chain_run.py tar <outdir>

  consumer_shape: down_dec | down_pre   （producer 由形状隐含：down_dec<-gate_up_dec 等）
  dumps_dir: run_chain_produce.sh 的 dumps_ordered/（tile_XXXX.bin，须覆盖全部 N tile）
  logical.bin: 等价的裸逻辑张量（f16 LE, M=1 为 K 个值, M=256 为 M*K 个值行优先）
"""
import hashlib
import importlib.util
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

WK = Path("/home/wenyang.zhang/aiacc/ipset/1_ip/GPLPU/v1.0/3_tool/tvgen/load_store_v3/MatMul_NT_w4f16/fpga_workspace")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, str(WK / rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


cr = _load("chain_repack", "scripts/chain_repack.py")
bcc = _load("build_c2_chain_case", "scripts/build_c2_chain_case.py")

# consumer_shape -> (M, K, N, producer_ntiles_expect)
CONSUMERS = {
    "down_dec": (1, 11008, 4096, 344),
    "down_pre": (256, 11008, 4096, 344),
}
GOLDEN_M256_BIN = WK / "scripts/golden_m256"
PRE_TENSORS = WK / "tensors/m256_k11008_n4096"


def load_logical(path, M, K, expect_tiles):
    """dumps_dir 或裸 bin -> f16 值列表。M=1: [K]; M=256: [M][K]。"""
    p = Path(path)
    if p.is_dir():
        tiles = sorted(p.glob("tile_*.bin"))
        if len(tiles) != expect_tiles:
            sys.exit(f"FATAL: {p} 有 {len(tiles)} 个 tile dump, 期望 {expect_tiles}（须覆盖全部 N tile）")
        raw = b"".join(t.read_bytes() for t in tiles)
    else:
        raw = p.read_bytes()
    want = M * K * 2
    if len(raw) != want:
        sys.exit(f"FATAL: 逻辑张量 {len(raw)} B != 期望 {want} B (M={M} K={K} f16)")
    flat = struct.unpack(f"<{M * K}e", raw)
    if M == 1:
        return list(flat)
    return [list(flat[m * K:(m + 1) * K]) for m in range(M)]


def repack(logical_src, consumer, out_hex):
    M, K, N, expect_tiles = CONSUMERS[consumer]
    vals = load_logical(logical_src, M, K, expect_tiles)
    # slice_stride 以 consumer 官方包的 slot_a 为准（布局常数，与输入集合有关）
    pkg = consumer_pkg_src(consumer)
    S = slot_stride_from_pkg(pkg)
    img = cr.build_a_image(vals, M, K, S)
    Path(out_hex).write_text(cr.to_hex_msb_first(img))
    print(f"[repack] -> {consumer}: slot_a {len(img)} B (S={S}) -> {out_hex}")
    print("REPACK_OK")


def consumer_pkg_src(consumer):
    cands = {
        "down_dec": [Path("/tmp/c2_peek/down_dec_t0")],
        "down_pre": [Path("/tmp/c2_pre_full/down_pre_t0"), Path("/tmp/c2_pre_peek/down_pre_t0")],
    }[consumer]
    for p in cands:
        if (p / "tiles/tile_0000/segments/slot_a_tensor.hex").is_file():
            return p
    sys.exit(f"FATAL: 官方 {consumer} 包未找到（{cands}；先 tar -xzf 官方包）")


def pack_golden_m256_hex(acc7):
    """acc7[1024] f32 -> bank6 256 行 MSB-first hex（pack_f16, out_words=128）。"""
    buf = bytearray(4096)
    for r in range(128):
        for n in range(4):
            struct.pack_into("<e", buf, r * 16 + 4 * n, acc7[2 * r * 4 + n])
            struct.pack_into("<e", buf, r * 16 + 4 * n + 2, acc7[(2 * r + 1) * 4 + n])
    return "".join(buf[i:i + 16][::-1].hex() + "\n" for i in range(0, 4096, 16))


def golden_files_m256(a_bin, tile, tmpdir):
    """C 复刻器出 8 SMC 的 acc7，打包成 hex。返回 {smc: hex_text}。"""
    subprocess.run([str(GOLDEN_M256_BIN), str(a_bin),
                    str(PRE_TENSORS / "bq_11008x4096_u4.bin"),
                    str(PRE_TENSORS / "scale_86x4096_f16.bin"),
                    str(PRE_TENSORS / "zp_86x4096_u4.bin"),
                    "11008", "4096", str(tile), str(tmpdir)],
                   check=True, capture_output=True)
    out = {}
    for s in range(8):
        acc7 = struct.unpack("<1024f", (Path(tmpdir) / f"{tile:04d}/bank6_smc{s}.f32").read_bytes())
        out[s] = pack_golden_m256_hex(acc7)
    return out


def slot_stride_from_pkg(pkg):
    raw = cr.load_hex_msb_first(pkg / "tiles/tile_0000/segments/slot_a_tensor.hex")
    return len(raw) // 8


def replace_slot_a(outdir, chain_hex, ntiles):
    """农场感知的 slot_a 替换：全部 tile 指向同一实体时只写实体一次（保 slim），
    否则逐 tile 换成真文件。"""
    import os
    links = [outdir / f"tiles/tile_{t:04d}/segments/slot_a_tensor.hex" for t in range(ntiles)]
    targets = {os.path.realpath(l) for l in links}
    if len(targets) == 1:
        Path(targets.pop()).write_text(chain_hex)
        print("[build_consumer] slot_a: 农场单实体替换")
    else:
        for l in links:
            l.unlink()
            l.write_text(chain_hex)
        print(f"[build_consumer] slot_a: {len(targets)} 个目标，逐 tile 真文件替换")


def build_consumer(pkg_src, logical_src, consumer, outdir):
    M, K, N, expect_tiles = CONSUMERS[consumer]
    pkg_src = Path(pkg_src)
    outdir = Path(outdir)
    if outdir.exists():
        shutil.rmtree(outdir)
    shutil.copytree(pkg_src, outdir, symlinks=True)

    vals = load_logical(logical_src, M, K, expect_tiles)
    S = slot_stride_from_pkg(pkg_src)
    chain_hex = cr.to_hex_msb_first(cr.build_a_image(vals, M, K, S))
    ntiles = N // 32

    if M == 1:
        bq, sc, zp = bcc.load_consumer_tensors()
        golden_fn = lambda t: {s: bcc.to_hex_lines(g[s]) for s, g in
                               bcc.golden_file_bytes(vals, bq, sc, zp, t).items()}
    else:
        # M=256: C 复刻器（f32 顺序舍入天然逐位一致），输入 f32(f16 值化) A bin
        a_bin = Path(tempfile.mkstemp(suffix=".bin", prefix="chain_a256_")[1])
        with a_bin.open("wb") as f:
            for row in vals:
                f.write(b"".join(struct.pack("<f", x) for x in row))
        tmpdir = tempfile.mkdtemp(prefix="g256_")
        golden_fn = lambda t: golden_files_m256(a_bin, t, tmpdir)

    try:
        replace_slot_a(outdir, chain_hex, ntiles)
        for t in range(ntiles):
            td = outdir / f"tiles/tile_{t:04d}"
            golden = golden_fn(t)
            for s in range(8):
                gp = td / f"golden/smc_{s}/output_bank/bank6_final.hex"
                gp.unlink()          # 农场符号链接：先删链再写真文件，勿穿透写共享实体
                gp.write_text(golden[s])
            if t % 32 == 31:
                print(f"[build_consumer] {t + 1}/{ntiles} tiles", flush=True)
    finally:
        if M != 1:
            a_bin.unlink(missing_ok=True)
            shutil.rmtree(tmpdir, ignore_errors=True)
    # 自检：全部 tile 的 slot_a 与链镜像一致
    h0 = hashlib.sha256(chain_hex.encode()).hexdigest()
    for t in range(ntiles):
        got = hashlib.sha256(
            (outdir / f"tiles/tile_{t:04d}/segments/slot_a_tensor.hex").read_bytes()).hexdigest()
        if got != h0:
            sys.exit(f"FATAL self-check: tile {t} slot_a 不一致")
    with (outdir / "README.md").open("a") as f:
        f.write(f"\n\n## chained 变体（chain_run.py build_consumer, 2026-10-23）\n"
                f"A = producer dumps 经 host repack 灌入；golden 按生成器语义从链式 A 重算。\n")
    print(f"BUILD_CONSUMER_OK {outdir} (self-check {ntiles}/{ntiles} slot_a 一致)")


def make_tar(outdir):
    outdir = Path(outdir)
    sums = []
    for p in sorted(outdir.rglob("*")):
        if p.is_file() and p.name != "PACKAGE_SHA256SUMS.txt":
            sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(outdir)}")
    (outdir / "PACKAGE_SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    tar_path = outdir.parent / f"{outdir.name}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(outdir, arcname=outdir.name)
    print(f"TAR_OK {tar_path}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "repack":
        repack(sys.argv[2], sys.argv[3], sys.argv[4])
    elif mode == "build_consumer":
        build_consumer(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    elif mode == "tar":
        make_tar(sys.argv[2])
    else:
        sys.exit(__doc__)
