"""hbm_map.py — HBM 地址地图唯一事实源 (L2 v2.0: W4 decode 三镜像常驻).

背景与约束 (盘点自 board_runners.py / test_u280_lmhead_board.py):

- HBM 容量 8GB (u280.HBM_SIZE_BYTES = 1<<33), 按 nibble 段 (256MB) 编址
  0x0-0xF 共 16 段.
- **现役窗按地址高位段散布** (nibble 分桶), 常驻区必须避开:
    0x0  nibble: A 窗 (rsqrt in/out, matmul A, RM 常量/val, add k=1,
                  prefill matmul A, mul prefill g0 sliced)
    0x1  nibble: matmul B (decode+prefill) / rsqrt LUT / mul prefill g1 /
                  rotate mask / add in0 / RM SMC1 窗 —— 现 lmhead W 也在此
    0x2  nibble: matmul scale
    0x3  nibble: matmul zp
    0x4  nibble: st0 累加器初值 (matmul decode+prefill 引擎读)
    0x7  nibble: 全部输出窗 (lmhead/matmul/mul/rotate/add out)
  且 rotate (A/mask/out) 与 add (in0/in1/out) 以 0x1000_0000 为 SMC 步长
  横跨全部低位 nibble (0x0-0x7, 前 2GB) —— 常驻区只能用段 0x8 起点
  (2GB) 以上的空闲区 (2GB-8GB 共 6GB).
- lmhead case 的 LDB AXI 流 (16500 stage, 8016 条): x 流 16 条烘焙在
  0x0+k*0x8000 (16 个 k-tile 基址), W 流 8000 条烘焙在
  0x1000_0000 + r*0x8_0000 + t*0x8000 (500 轮 x 16 k-tile); out STB
  绝对烘焙 0x7000_0000. 故 W 迁移 = 显式 axi_rebase 表, 只把
  old_base >= 0x1000_0000 的 W 流指令平移 (LMHEAD_W_BASE - 0x1000_0000),
  x 流与 out 不动 —— 不能用 anchor 平移: min_old_base=0x0 属 x 流,
  anchor 法会把 x 流也搬走.

布局决策 (L2 v3.0, 2026-11-25 定案; 取代 v2.0 连续层步进案):
- **W4 decode 三镜像 (B/scale/zp) 全常驻 5.02GB**: prefill 镜像因 M=256
  无 tile 复用不常驻 (物理不可行, 全常驻需 ~30GB); prefill 全 host 定案.
- **任何槽不得跨 256MB 伪通道界** (v3 核心不变量): 引擎读流跨
  0xC0000000 确定性挂死 (走层 #47 实锤, 与 host XDMA 跨界 512+wedge
  同界); v2.0 连续层步进使 20/224 槽跨界 -> 避界 bump 分配, 槽地址
  查表 (_W4_SLOT_TABLE), 层间/层内留空隙 <0.5GB.
- 0x4 段 (256MB) 现仅 st0 用 512KB, 余量给 lmhead W (250MB, 基址
  0x4040_0000) —— 与 st0 同段但错开 3.5MB, 无第三方踩踏.
- W4 常驻区 0x8000_0000 (2GB, 段 0x8 起点) 起, 避界空隙后顶部仍
  <8GB; 远在全部现役窗 (≤0x7 段, <2GB) 之上.
- zp/scale 压缩布局 (每 kb 块 0x100 -> 前 0x80, 尾部全零无损):
  生成器烘焙常数经 _w_resident_v2 九 pkg 树 0 FAIL 验证:
    qkvo/gate_up (K=4096, nkb=16): B tile 0x10000 intlv 0x2000 kb 0x200;
      zp/sc tile 0x4000 intlv 0x800 kb 0x80 (16*0x80=0x800 恰满)
    down (K=11008, nkb=43): B tile 0x40000 intlv 0x8000 kb 0x200;
      zp/sc tile 0x10000 intlv 0x2000 kb 0x80 (43*0x80=0x1580 补零至 0x2000)
  层内 7 proj 槽: q/k/v/o 各 0xC00000 (12MB), gate/up 各 0x2040000
  (32.25MB), down 0x3000000 (48MB) —— 层内偏移见 W4_PROJ_OFFSET.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

NUM_SMC = 8
NUM_LAYERS = 32
VOCAB = 32000

# ---- 现役段基址 (A2 不动; 引擎/A1 目标地址用) ----
A_BASE = 0x0000_0000          # nibble 0x0: A 窗
B_BASE = 0x1000_0000          # nibble 0x1: matmul B 等 (现 lmhead W 同段)
SCALE_BASE = 0x2000_0000      # nibble 0x2
ZP_BASE = 0x3000_0000         # nibble 0x3
ST0_BASE = 0x4000_0000        # nibble 0x4: st0 累加器初值
OUT_BASE = 0x7000_0000        # nibble 0x7: 全部输出窗

# ---- lmhead W (A2 迁出 0x1 踩踏区 -> 0x4 段余量) ----
LMHEAD_W_ROUNDS = 500                       # VOCAB/64
LMHEAD_W_ROUND_STRIDE = 0x8_0000            # 512KB/轮 (16 tile * 8 smc * 4KB)
LMHEAD_W_BASE = 0x4040_0000                 # st0 上界 0x4008_0000 之上 4MB 对齐
# W 区 [LMHEAD_W_BASE, +250MB) 上界 0x4FA0_0000, 仍在 0x5 段 (<1.25GB) 内 ✓

# ---- W4 decode 三镜像全常驻 (L2 v3.0, 2026-11-25 二反转动案) ----
W4_RESIDENT_BASE = 0x8000_0000              # 2GB, 全部现役窗 (<2GB) 之上
W4_PC_STRIDE = 0x1000_0000                  # 256MB, HBM 伪通道粒度
# 【v3 核心不变量】任何常驻槽不得跨 256MB 伪通道界:
#   引擎读流跨 0xC0000000 确定性挂死 —— 走层挂 #47 (gate_proj,6) = 全图
#   首个跨界槽, SV3 证其内容字节级 MATCH 仍挂; E0(0xB9308000)/E1
#   (0xC8000000)/E2(4GB) 三个不跨界探针全 PASS x20; 与 host XDMA 单传
#   跨界 512+wedge 同界 (u280.py HBM_PC_STRIDE)。3GB 以下的界引擎可跨
#   (L1 up 跨 0x90000000 / L3 v 跨 0xA0000000 走层 PASS), 但 v3 一律
#   全避 (保守, 空隙代价 <0.5GB)。
W4_EXCLUDE: tuple = ()  # ((lo,hi), ...) 分配排除区, 预留给区域毒扩展

# proj -> (N, K, nkb, S, intlv_zs)
#   S        = runner 镜像 per-SMC 切片步长 (= B 的 gr_intlv)
#   intlv_zs = 常驻区 zp/scale 的 gr_intlv (压缩布局; 生成器烘焙值)
# 派生: tiles = N//32; stride_b = 8*S; stride_zs = 8*intlv_zs;
#       kb 步长 B 0x200 / zp+sc 0x80 (全线一致)
_W4_PROJ_SPEC = {
    "q_proj":    (4096,  4096, 16, 0x2000, 0x800),
    "k_proj":    (4096,  4096, 16, 0x2000, 0x800),
    "v_proj":    (4096,  4096, 16, 0x2000, 0x800),
    "o_proj":    (4096,  4096, 16, 0x2000, 0x800),
    "gate_proj": (11008, 4096, 16, 0x2000, 0x800),
    "up_proj":   (11008, 4096, 16, 0x2000, 0x800),
    "down_proj": (4096, 11008, 43, 0x8000, 0x2000),
}
W4_PROJ_ORDER = ("q_proj", "k_proj", "v_proj", "o_proj",
                 "gate_proj", "up_proj", "down_proj")

# 张量区内 kb 步长 (生成器烘焙, _w_resident_v2 meta 实锤)
W4_KB_STRIDE_B = 0x200
W4_KB_STRIDE_ZS = 0x80


def w4_proj_spec(proj: str) -> dict:
    """proj 的常驻布局规格 (tiles/步长/三区大小), 全部静态派生."""
    if proj not in _W4_PROJ_SPEC:
        raise ValueError(f"未知 proj: {proj!r}")
    n, k, nkb, s, intlv_zs = _W4_PROJ_SPEC[proj]
    tiles = n // 32
    stride_b = NUM_SMC * s
    stride_zs = NUM_SMC * intlv_zs
    return {
        "N": n, "K": k, "nkb": nkb, "S": s, "tiles": tiles,
        "intlv_zs": intlv_zs,
        "stride_b": stride_b,            # B 镜像 tile 步长 (= 生产窗 pitch)
        "stride_zs": stride_zs,          # zp/scale 常驻 tile 步长
        "region_b": tiles * stride_b,    # B 区字节
        "region_zs": tiles * stride_zs,  # scale/zp 各区字节
        "slot_bytes": tiles * (stride_b + 2 * stride_zs),
    }


# ---- 标称层内 7 proj 槽偏移 (v3 仅作文档/兼容参考; 实际地址以
# _W4_SLOT_TABLE 为准 —— 避界 bump 分配会在跨界处留空隙) ----
_PROJ_OFF = {}
_proj_sizes = {}
_off = 0
for _p in W4_PROJ_ORDER:
    _sz = w4_proj_spec(_p)["slot_bytes"]
    _PROJ_OFF[_p] = _off
    _proj_sizes[_p] = _sz
    _off += _sz

W4_PROJ_IMAGE_BYTES = _proj_sizes          # proj -> 槽字节 (三镜像合计)
W4_PROJ_OFFSET = dict(_PROJ_OFF)           # proj -> 标称层内偏移 (非实际)
W4_LAYER_STRIDE = _off                     # 0x0A08_0000 标称层足印 (非实际)
W4_TOTAL_BYTES = W4_LAYER_STRIDE * NUM_LAYERS  # 内容总量 5.02GB (无空隙)

# 槽内张量区偏移 (B 在前, scale 次之, zp 殿后 —— 与生成器 slot_segments 一致)
W4_TENSOR_ORDER = ("b", "scale", "zp")


def _build_slot_table() -> tuple[dict, int]:
    """避界 bump 分配 (v3): 槽序 = layer 0..31 x W4_PROJ_ORDER; 当前
    256MB 界余量放不下整槽则推进到下一界起点 (空隙作废); W4_EXCLUDE
    排除区整体跳过。全部槽 (12/33/48MB) 均 < 256MB, 必可放置。"""
    table: dict = {}
    cur = W4_RESIDENT_BASE
    for layer in range(NUM_LAYERS):
        for proj in W4_PROJ_ORDER:
            n = _proj_sizes[proj]
            while True:
                room = W4_PC_STRIDE - (cur % W4_PC_STRIDE)
                if room < n:
                    cur += room            # 推进到下一 256MB 界起点
                    continue
                skip = False
                for lo, hi in W4_EXCLUDE:
                    if cur < hi and cur + n > lo:
                        cur = hi
                        skip = True
                        break
                if skip:
                    continue
                break
            table[(layer, proj)] = cur
            cur += n
    return table, cur


_W4_SLOT_TABLE, W4_RESIDENT_TOP = _build_slot_table()


def w4_resident_addr(layer: int, proj: str) -> int:
    """W4 decode 常驻槽基址: layer 层 proj 投影的 B 区第 0 tile 起址."""
    if not 0 <= layer < NUM_LAYERS:
        raise ValueError(f"layer 越界: {layer}")
    if proj not in W4_PROJ_OFFSET:
        raise ValueError(f"未知 proj: {proj!r}")
    return _W4_SLOT_TABLE[(layer, proj)]


def w4_resident_tensor_addr(layer: int, proj: str, tensor: str) -> int:
    """常驻槽内张量区 (b/scale/zp) 第 0 tile 起址."""
    spec = w4_proj_spec(proj)
    if tensor == "b":
        off = 0
    elif tensor == "scale":
        off = spec["region_b"]
    elif tensor == "zp":
        off = spec["region_b"] + spec["region_zs"]
    else:
        raise ValueError(f"未知张量: {tensor!r} (b/scale/zp)")
    return w4_resident_addr(layer, proj) + off


def w4_resident_tile_addr(layer: int, proj: str, tensor: str,
                          tile: int) -> int:
    """常驻槽内张量区第 tile 片起址 (F2 批 b0 的基址 = tile=b0*8)."""
    spec = w4_proj_spec(proj)
    if not 0 <= tile < spec["tiles"]:
        raise ValueError(f"tile 越界: {tile} (tiles={spec['tiles']})")
    stride = spec["stride_b"] if tensor == "b" else spec["stride_zs"]
    return w4_resident_tensor_addr(layer, proj, tensor) + tile * stride


def lmhead_w_addr(round_idx: int) -> int:
    """lmhead W 第 round_idx 轮镜像起址."""
    if not 0 <= round_idx < LMHEAD_W_ROUNDS:
        raise ValueError(f"lmhead round 越界: {round_idx}")
    return LMHEAD_W_BASE + round_idx * LMHEAD_W_ROUND_STRIDE


# ---------------------------------------------------------------------------
# 自校: 全图无交叠 + 容量在界内
# ---------------------------------------------------------------------------

def check_overlap() -> None:
    """静态断言: 常驻区之间、常驻区与现役窗之间无交叠.

    常驻区只落在 0x4 段 (lmhead W, 与 st0 错开) 与 0x8000_0000 以上
    (W4 decode); 现役窗全部 < 2GB (0x0-0x7 段), 故只需校验常驻区
    自身排序与界内.
    """
    # st0 (ST0_BASE, 512KB) 与 lmhead W 不重叠
    st0_hi = ST0_BASE + 0x8_0000
    assert LMHEAD_W_BASE >= st0_hi, (
        f"lmhead W 基址 0x{LMHEAD_W_BASE:08x} 压 st0 上界 0x{st0_hi:08x}")
    # lmhead W 不越出 0x5 段
    lmh_hi = LMHEAD_W_BASE + LMHEAD_W_ROUNDS * LMHEAD_W_ROUND_STRIDE
    assert lmh_hi <= 0x5000_0000, (
        f"lmhead W 上界 0x{lmh_hi:08x} 越出 0x5 段")
    # W4 v3: 槽表不跨 256MB 界 + 槽间无交叠 + 不触排除区 + 顶部在 8GB 内
    slots = sorted((addr, addr + W4_PROJ_IMAGE_BYTES[proj], layer, proj)
                   for (layer, proj), addr in _W4_SLOT_TABLE.items())
    for i, (lo, hi, layer, proj) in enumerate(slots):
        assert lo % W4_PC_STRIDE + (hi - lo) <= W4_PC_STRIDE, (
            f"L{layer} {proj} 跨 256MB 伪通道界: [{lo:#x},{hi:#x})")
        for elo, ehi in W4_EXCLUDE:
            assert hi <= elo or lo >= ehi, (
                f"L{layer} {proj} 触排除区 [{elo:#x},{ehi:#x})")
        if i:
            assert lo >= slots[i - 1][1], (
                f"L{layer} {proj} @{lo:#x} 与前槽交叠 "
                f"(上槽顶 {slots[i - 1][1]:#x})")
    assert W4_RESIDENT_TOP <= 0x2_0000_0000, (
        f"W4 常驻顶 0x{W4_RESIDENT_TOP:x} 越出 8GB HBM")
    assert len(_W4_SLOT_TABLE) == NUM_LAYERS * len(W4_PROJ_ORDER)
    # 标称层内 7 proj 偏移严格递增且都在标称层步进内 (兼容参考用)
    offs = [W4_PROJ_OFFSET[p] for p in W4_PROJ_ORDER]
    assert offs == sorted(offs), "层内 proj 偏移非递增"
    last = W4_PROJ_ORDER[-1]
    assert W4_PROJ_OFFSET[last] + W4_PROJ_IMAGE_BYTES[last] <= W4_LAYER_STRIDE
    # 槽内三区紧密排列且恰满槽
    for p in W4_PROJ_ORDER:
        spec = w4_proj_spec(p)
        assert spec["region_b"] + 2 * spec["region_zs"] == spec["slot_bytes"]
        assert spec["stride_b"] == NUM_SMC * spec["S"]
        assert spec["stride_zs"] == NUM_SMC * spec["intlv_zs"]
        # zp/scale 压缩切片必须装得下 nkb 个 0x80 块
        assert spec["nkb"] * W4_KB_STRIDE_ZS <= spec["intlv_zs"]
        assert spec["nkb"] * W4_KB_STRIDE_B <= spec["S"]


if __name__ == "__main__":
    check_overlap()
    print("HBM 地图自校 PASS (v3 避界布局)")
    print(f"  lmhead W: [0x{LMHEAD_W_BASE:08x}, "
          f"0x{LMHEAD_W_BASE + LMHEAD_W_ROUNDS * LMHEAD_W_ROUND_STRIDE:08x}) "
          f"({LMHEAD_W_ROUNDS} 轮 x 512KB = 250MB)")
    span = W4_RESIDENT_TOP - W4_RESIDENT_BASE
    print(f"  W4 decode 常驻: [0x{W4_RESIDENT_BASE:08x}, "
          f"0x{W4_RESIDENT_TOP:010x}) 内容 "
          f"{W4_TOTAL_BYTES / 2**30:.2f}GB + 避界空隙 "
          f"{(span - W4_TOTAL_BYTES) / 2**20:.0f}MB = 跨度 "
          f"{span / 2**30:.2f}GB")
    for p in W4_PROJ_ORDER:
        spec = w4_proj_spec(p)
        print(f"    {p:10s} 槽 {W4_PROJ_IMAGE_BYTES[p] / 2**20:6.2f}MB "
              f"L0 @{_W4_SLOT_TABLE[(0, p)]:#010x} "
              f"L31 @{_W4_SLOT_TABLE[(31, p)]:#010x} "
              f"(B {spec['region_b'] // 2**10}KB + sc/zp "
              f"2x{spec['region_zs'] // 2**10}KB, tiles={spec['tiles']})")
    gaps = []
    prev_hi = None
    for (layer, proj), addr in sorted(_W4_SLOT_TABLE.items(),
                                      key=lambda kv: kv[1]):
        if prev_hi is not None and addr > prev_hi:
            gaps.append((prev_hi, addr))
        prev_hi = addr + W4_PROJ_IMAGE_BYTES[proj]
    print(f"  避界空隙 {len(gaps)} 处: "
          + ", ".join(f"[{g:#x},{t:#x}) {(t - g) // 2**20}MB"
                      for g, t in gaps[:8]))
