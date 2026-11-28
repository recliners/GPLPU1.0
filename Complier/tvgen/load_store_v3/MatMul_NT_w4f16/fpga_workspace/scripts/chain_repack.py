#!/usr/bin/env python3
"""w4f16 链式 repack 原型：producer 拼接输出 -> 逻辑 [M][32] -> consumer A slot 镜像。

布局规格（2026-10-22 实证钉死，三重来源互证：生成器 pack 代码 / slot 文件解码 /
                   rebind_hbm_global_slots）：

producer 拼接输出（bank6 f16, per-tile, out_words 个 word）:
  stitched 256B block k, SMC s 占 [k*256+s*32, +32) = word 2k, 2k+1
  word w: 字节 4n   = (行 4k+2w,   列 4s+(3-n))
          字节 4n+2 = (行 4k+2w+1, 列 4s+(3-n))     f16 LE

consumer A v2 slot 镜像（slot_a_tensor.hex 二进制形式）:
  8 个 SMC 切片，切片 s 位于 [s*S, s*S+S)，S = slice_stride，零填充
  M=1  : 切片 s, k-chunk b(256 k/块, 共 K/256 块), 字 j(0..3) @ b*64+j*16:
           kk = [2s, 2s+1, 2s+16, 2s+17][j]; lane r(0..7): k = b*256+kk+32r
  M=256: 切片 s, chunk b, k32(0..7), 字 j(0..127) @ b*16384+k32*2048+j*16:
           g = 行组 m//8; j = (2g + kk//16)*2 + kk%2;  s = (kk//2)%8
           lane = m%8; kk = k%32; k32 = (k%256)//32; k = 32t+c 时 b=t//8, k32=t%8, kk=c

用法:
  chain_repack.py c0a              # 验收1: 944 tile 我的解交织 vs runner deinterleave 逐字节
  chain_repack.py c0b              # 验收2: 我的 A 布局 vs 生成器 slot_a 文件 逐字节
  chain_repack.py chain <prod> <cons> <out.hex>   # 生成链式 consumer slot_a（hex 行 MSB-first）
"""
import json
import struct
import sys
from pathlib import Path

WK = Path("/home/wenyang.zhang/aiacc/ipset/1_ip/GPLPU/v1.0/3_tool/tvgen/load_store_v3/MatMul_NT_w4f16/fpga_workspace")
RUNNER = Path("/home/wenyang.zhang/aiacc/ipset/1_ip/GPLPU/v1.0/2_verification/aiacc/testbench/sim/aiacc_u280_case_runner.py")

SHAPES = {  # name -> (M, K, N)
    "down_dec": (1, 11008, 4096), "gate_up_dec": (1, 4096, 11008),
    "down_pre": (256, 11008, 4096), "gate_up_pre": (256, 4096, 11008),
}
PRODUCER_OF = {"down_dec": "gate_up_dec", "down_pre": "gate_up_pre"}  # FFN 链


# ---------- hex / 二进制工具 ----------
def load_hex_msb_first(p):
    buf = b""
    for ln in Path(p).read_text().splitlines():
        ln = ln.strip()
        if ln:
            buf += bytes.fromhex(ln)[::-1]   # 16B beat MSB-first -> LE
    return buf


def to_hex_msb_first(buf):
    lines = []
    for off in range(0, len(buf), 16):
        lines.append(buf[off:off + 16][::-1].hex())
    return "\n".join(lines) + "\n"


# ---------- producer 侧：拼接区 <-> 逻辑 [M][32] ----------
def stitched_from_golden(gdir, blocks):
    """8 个 SMC 的 bank6 golden -> stitched 字节流（硬件 store 的 HBM 形态）。"""
    out = bytearray(blocks * 256)
    for s in range(8):
        bank = load_hex_msb_first(gdir / f"smc_{s}/output_bank/bank6_final.hex")
        for k in range(blocks):
            src = bank[k * 32: k * 32 + 32]
            out[k * 256 + s * 32: k * 256 + s * 32 + 32] = src
    return bytes(out)


def deinterleave(stitched, blocks, m_rows):
    """我的解交织实现 -> [m_rows][32] f16 值（与 runner deinterleave_stitched_ordered 同约定）。"""
    vals = [[0.0] * 32 for _ in range(blocks * 4)]
    for k in range(blocks):
        for s in range(8):
            base = k * 256 + s * 32
            for w in (0, 1):
                for n in range(4):
                    col = 4 * s + (3 - n)
                    r0 = 4 * k + 2 * w
                    vals[r0][col] = struct.unpack_from("<e", stitched, base + w * 16 + 4 * n)[0]
                    vals[r0 + 1][col] = struct.unpack_from("<e", stitched, base + w * 16 + 4 * n + 2)[0]
    return vals[:m_rows]


# ---------- consumer 侧：逻辑值 -> A slot 镜像 ----------
def a_offset(m, k, M, S):
    """A[m][k] (f16) 在 consumer slot_a 镜像里的字节偏移。"""
    if M == 1:
        b, rem = divmod(k, 256)
        kk, r = rem % 32, rem // 32
        s = (kk // 2) % 8
        j = (kk // 16) * 2 + kk % 2
        return s * S + b * 64 + j * 16 + r * 2, None
    b, rem = divmod(k, 256)
    k32, kk = rem // 32, rem % 32
    g, lane = divmod(m, 8)
    s = (kk // 2) % 8
    j = k32 * 0 + (2 * g + kk // 16) * 2 + kk % 2        # j 为块内字(0..127)
    return s * S + b * 16384 + k32 * 2048 + j * 16 + lane * 2, None


def build_a_image(vals, M, K, S):
    """vals: M=1 -> [K] f16值; M=256 -> [M][K]。返回 8*S 字节镜像。"""
    img = bytearray(8 * S)
    if M == 1:
        for k in range(K):
            off, _ = a_offset(0, k, M, S)
            img[off:off + 2] = struct.pack("<e", vals[k])
    else:
        for m in range(M):
            for k in range(K):
                off, _ = a_offset(m, k, M, S)
                img[off:off + 2] = struct.pack("<e", vals[m][k])
    return bytes(img)


# ---------- C0a: 解交织 vs runner ----------
def c0a():
    import importlib.util
    spec = importlib.util.spec_from_file_location("runner", str(RUNNER))
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    bad = 0
    for shape, (M, K, N) in SHAPES.items():
        ntiles = N // 32
        blocks = 1 if M == 1 else 64
        for t in range(ntiles):
            gdir = WK / "bundles" / shape / f"tile_{t:04d}" / "golden"
            stitched = stitched_from_golden(gdir, blocks)
            mine = b"".join(struct.pack("<e", v) for row in deinterleave(stitched, blocks, M) for v in row)
            ref = runner.deinterleave_stitched_ordered(stitched, 6, 2 * blocks, M)
            if mine != ref:
                bad += 1
                print(f"  MISMATCH {shape} tile {t}")
        print(f"[c0a] {shape} {ntiles} tiles done")
    print("C0a_ALL_MATCH" if bad == 0 else f"C0a_MISMATCH_{bad}")
    return bad == 0


# ---------- C0b: A 布局 vs 生成器 slot_a ----------
def f16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def c0b():
    bad = 0
    for shape, (M, K, N) in SHAPES.items():
        tdir = WK / "tensors" / f"{'m1' if M == 1 else 'm256'}_k{K}_n{N}"
        raw = (tdir / f"a_{M}x{K}_f32.bin").read_bytes()
        if M == 1:
            vals = [f16(x) for x in struct.unpack(f"<{K}f", raw)]
        else:
            flat = struct.unpack(f"<{M * K}f", raw)
            vals = [[f16(flat[m * K + k]) for k in range(K)] for m in range(M)]
        ref = load_hex_msb_first(WK / "bundles" / shape / "tile_0000/segments/slot_a_tensor.hex")
        S = len(ref) // 8
        mine = build_a_image(vals, M, K, S)
        # 只比对非零区（生成器镜像其余为零，我的也是零）
        if mine != ref:
            diff = [i for i in range(len(ref)) if mine[i] != ref[i]]
            print(f"  MISMATCH {shape}: {len(diff)} bytes differ, first at {diff[:5]}")
            bad += 1
        else:
            print(f"[c0b] {shape} slot_a byte-exact ({len(ref)} B, S={S})")
    print("C0b_ALL_MATCH" if bad == 0 else f"C0b_MISMATCH_{bad}")
    return bad == 0


# ---------- chain: producer golden -> consumer slot_a ----------
def chain(producer, consumer, out_path):
    Mp, Kp, Np = SHAPES[producer]
    Mc, Kc, Nc = SHAPES[consumer]
    assert Np == Kc, f"链形状不配: {producer} N={Np} != {consumer} K={Kc}"
    # consumer S 从它自己的 bundle 取（slice_stride 与输入集合有关）
    cons_a = load_hex_msb_first(WK / "bundles" / consumer / "tile_0000/segments/slot_a_tensor.hex")
    S = len(cons_a) // 8
    img = bytearray(8 * S)
    blocks = 1 if Mp == 1 else 64
    ntiles = Np // 32
    for t in range(ntiles):
        gdir = WK / "bundles" / producer / f"tile_{t:04d}" / "golden"
        stitched = stitched_from_golden(gdir, blocks)
        logical = deinterleave(stitched, blocks, Mp)     # [Mp][32] f16
        for m in range(Mp):
            for c in range(32):
                k = 32 * t + c
                off, _ = a_offset(m, k, Mc, S)
                img[off:off + 2] = struct.pack("<e", logical[m][c])
    Path(out_path).write_text(to_hex_msb_first(bytes(img)))
    print(f"[chain] {producer} -> {consumer}: slot_a {len(img)} B -> {out_path}")
    print("CHAIN_IMAGE_OK")
    return True


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "c0a":
        ok = c0a()
    elif mode == "c0b":
        ok = c0b()
    elif mode == "chain":
        ok = chain(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit(__doc__)
    sys.exit(0 if ok else 1)
