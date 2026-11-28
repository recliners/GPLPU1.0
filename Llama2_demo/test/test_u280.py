"""U280 驱动接口的契约测试 (host 侧, 无需板卡).

锁定句柄制多 stage case 流程 (2026-10-14 起算子 IQ 唯一形态) 的调用契约:
- store_case: 读 data_list 入库, IQ 按 data_list 顺序存储, 返回 int 句柄;
  发现 ldb_axi/stb_axi 时逐条记下指令存储的原始地址 (AXIAddrRef)
- rebase_case_axi: 锚点平移 patch IQ 微指令地址, 产出**新句柄**;
  仓库原件逐字节不动 (每次地址更新 new 一个 IQ)
- launch_case: 逐 stage 按 beat 缓存装载 -> IQ_EN (vld 扫描推导) ->
  START; 同步语义 (返回即全部 DONE); 校验使能 ⊆ 本 build 已实现通道
- h2c/c2h 同步语义; c2h 返回 bytes 且长度等于 nbytes
- mock 后端可用 (init/h2c/launch_case/c2h 全流程, packer/START 仅记录)
- IQFile 解析正确 (case 时序交付格式; launch_iq 回归基线路径)
- 真实驱动在无板卡机器上 init_device 抛 U280Error, 让上层能优雅 SKIP

真实硬件联调时, 若修改调用契约请同步本文件.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# 仓库无包结构: 测试文件位置即仓库根/test, 无需手动 sys.path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from u280 import (  # noqa: E402
    AXI_SLOT_IDS,
    FIELD_MASK40,
    GR_BASE_BIT_LO,
    GR_INTLV_BIT_LO,
    HBM_SIZE_BYTES,
    IQ_PLANE_BYTES,
    IQ_SLOT_MAP,
    IQ_WINDOW_BASE,
    IQFile,
    U280,
    U280Error,
)

SAMPLE_CASE = ROOT / "IQ" / "sample"

# sample case 已知事实 (2026-10-14 从交付文件解析; 与 sub_lcs 同构):
# stage0 = LDB(26)+LDB_AXI(27) 各 5 条; stage1 = 17 通道; stage2 = STB(24)+STB_AXI(25) 各 2 条
SAMPLE_MASKS = [(1 << 26) | (1 << 27),
                (1 << 68) | (1 << 69) | (1 << 70) | (1 << 8) | (1 << 7)
                | (1 << 42) | (1 << 43) | (1 << 44) | (1 << 63)
                | (1 << 31) | (1 << 32) | (1 << 33) | (1 << 34)
                | (1 << 16) | (1 << 17) | (1 << 18) | (1 << 20),
                (1 << 24) | (1 << 25)]
SAMPLE_LDB_BASES = [0x0, 0x1000, 0x1800, 0x2000, 0x2800]
SAMPLE_STB_BASES = [0x3000, 0x3800]
SAMPLE_INTLV = 0x10000000


# ---------------------------------------------------------------------------
# SPEC §7.2.3 slot map (常量自洽)
# ---------------------------------------------------------------------------


def test_slot_map_matches_spec():
    """slot map 与 SPEC §7.2.3 全表一致: 94 通道紧打包, 共用 662B."""
    assert len(IQ_SLOT_MAP) == 94
    assert IQ_SLOT_MAP[0] == (0, 7)          # ID0 intadd 8B
    assert IQ_SLOT_MAP[24] == (196, 208)     # STB 13B
    assert IQ_SLOT_MAP[25] == (209, 227)     # STB_AXI 19B
    assert IQ_SLOT_MAP[26] == (228, 241)     # LDB 14B
    assert IQ_SLOT_MAP[27] == (242, 261)     # LDB_AXI 20B
    assert IQ_SLOT_MAP[28] == (262, 267)     # RtoVR 首通道 6B
    assert IQ_SLOT_MAP[91] == (640, 645)     # RtoVR 末通道
    assert IQ_SLOT_MAP[92] == (646, 655)     # DS 10B
    assert IQ_SLOT_MAP[93] == (656, 661)     # INTLV 6B
    # 紧打包: 后一槽起点 = 前一槽终点 + 1; 全部落在 4KB 平面内
    for i in range(1, len(IQ_SLOT_MAP)):
        assert IQ_SLOT_MAP[i][0] == IQ_SLOT_MAP[i - 1][1] + 1
    assert all(0 <= s <= e < IQ_PLANE_BYTES for s, e in IQ_SLOT_MAP)


# ---------------------------------------------------------------------------
# 参数校验: init / h2c / c2h / launch_case
# ---------------------------------------------------------------------------


def test_init_unknown_backend():
    with pytest.raises(U280Error, match="未知 backend"):
        U280(backend="")


def test_call_before_init_raises():
    u = U280(backend="mock")
    with pytest.raises(U280Error, match="设备未初始化"):
        u.h2c(b"x", 0, 1)
    with pytest.raises(U280Error, match="设备未初始化"):
        u.c2h(0, 1)
    with pytest.raises(U280Error, match="设备未初始化"):
        u.launch_case(1)


def test_h2c_addr_oob():
    u = U280(backend="mock"); u.init_device()
    with pytest.raises(U280Error, match="地址越界"):
        u.h2c(b"x", HBM_SIZE_BYTES - 1, 2)
    with pytest.raises(U280Error, match="字节数非法"):
        u.h2c(b"x", 0, 0)
    with pytest.raises(U280Error, match="长度.*<"):
        u.h2c(b"x", 0, 2)


def test_c2h_addr_oob():
    u = U280(backend="mock"); u.init_device()
    with pytest.raises(U280Error, match="地址越界"):
        u.c2h(HBM_SIZE_BYTES - 1, 2)
    with pytest.raises(U280Error, match="字节数非法"):
        u.c2h(0, -1)


# ---------------------------------------------------------------------------
# store_case: data_list 顺序入库 + AXI 地址记录 + vld 掩码推导
# ---------------------------------------------------------------------------


def test_store_case_sample_structure():
    """IQ/sample 入库: 3 stage, entry 顺序 == data_list 行序, beat 数正确."""
    u = U280(backend="mock")
    h = u.store_case(SAMPLE_CASE)
    info = u.case_stages(h)
    assert [s["stage"] for s in info] == [0, 1, 2]
    assert info[0]["mem_names"] == ["inst_mem_ldb", "inst_mem_ldb_axi"]
    assert info[0]["iq_ids"] == [26, 27]
    assert info[2]["mem_names"] == ["inst_mem_stb", "inst_mem_stb_axi"]
    assert info[2]["iq_ids"] == [24, 25]
    assert len(info[1]["mem_names"]) == 17
    # beat 数与 sub_lcs 同构 case 的已验证值一致
    assert [s["n_beats"] for s in info] == [20, 289, 8]


def test_store_case_records_axi_addr_refs():
    """ldb_axi/stb_axi 指令存储的原始地址在入库时逐条记下 (AXIAddrRef)."""
    u = U280(backend="mock")
    h = u.store_case(SAMPLE_CASE)
    info = u.case_stages(h)
    assert info[0]["n_ldb_axi"] == 5 and info[0]["n_stb_axi"] == 0
    assert info[2]["n_ldb_axi"] == 0 and info[2]["n_stb_axi"] == 2
    ent = u._case_entry(h)
    assert [r.old_base for r in ent.ldb_axi] == SAMPLE_LDB_BASES
    assert [r.old_base for r in ent.stb_axi] == SAMPLE_STB_BASES
    assert all(r.old_intlv == SAMPLE_INTLV
               for r in (*ent.ldb_axi, *ent.stb_axi))
    # ref 三级定位与 entry 一致: stage0 entry1 = ldb_axi, stage2 entry1 = stb_axi
    assert {(r.stage_idx, r.entry_idx) for r in ent.ldb_axi} == {(0, 1)}
    assert {(r.stage_idx, r.entry_idx) for r in ent.stb_axi} == {(2, 1)}
    assert [r.inst_idx for r in ent.ldb_axi] == [0, 1, 2, 3, 4]


def test_store_case_derives_vld_mask():
    """IQ_EN 掩码 = 各通道指令 vld (bit 0) 扫描推导 (SPEC §11.2.5/§8.8)."""
    u = U280(backend="mock")
    h = u.store_case(SAMPLE_CASE)
    masks = [s["iq_mask"] for s in u.case_stages(h)]
    assert masks == SAMPLE_MASKS
    # 与 sub_lcs 已验证掩码逐位一致 (同构互证)
    assert masks[0] == 0x0C000000
    assert masks[1] == 0x7080001C0780170180
    assert masks[2] == 0x03000000


def test_store_case_iq_stored_in_data_list_order():
    """IQ 在仓库中严格按 data_list 顺序存储: stage beat 缓存 = 逐文件顺序拼接."""
    u = U280(backend="mock")
    h = u.store_case(SAMPLE_CASE)
    ent = u._case_entry(h)
    for s_idx, stage in enumerate(ent.stages):
        # 独立重算: 按 data_list 行序逐文件取 beats 拼接
        dl = SAMPLE_CASE / f"stage{s_idx}" / "data_list_inst_subq0.txt"
        expect = []
        for line in dl.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                expect.extend(IQFile.load(SAMPLE_CASE / f"stage{s_idx}" / parts[1]).beats())
        assert list(stage.beats) == expect


def test_store_case_errors(tmp_path):
    """错误路径: case 目录不存在 / data_list 点名文件缺失 / 无 stage 目录."""
    u = U280(backend="mock")
    with pytest.raises(U280Error, match="case 目录不存在"):
        u.store_case(tmp_path / "nonexistent")
    empty = tmp_path / "empty_case"
    empty.mkdir()
    with pytest.raises(U280Error, match="stage"):
        u.store_case(empty)
    bad = tmp_path / "bad_case" / "stage0"
    bad.mkdir(parents=True)
    (bad / "data_list_inst_subq0.txt").write_text(
        "inst_mem_ldb iq_inst_ldb_subq0.txt\n", encoding="utf-8")
    with pytest.raises(U280Error, match="文件缺失"):
        u.store_case(bad.parent)


def test_unknown_handle_rejected():
    u = U280(backend="mock")
    u.init_device()
    with pytest.raises(U280Error, match="未知 case 句柄"):
        u.case_stages(999)
    with pytest.raises(U280Error, match="未知 case 句柄"):
        u.rebase_case_axi(999, [0x1000_0000])
    with pytest.raises(U280Error, match="未知 case 句柄"):
        u.launch_case(999)


# ---------------------------------------------------------------------------
# rebase_case_axi: 锚点平移 / 原件不可变 / 逃生舱
# ---------------------------------------------------------------------------


def _axi_bases(u, handle, stage_idx, entry_idx):
    f = u._case_entry(handle).stages[stage_idx].entries[entry_idx].iqfile
    return [ins.base_addr for ins in f.instructions]


def _all_beats_bytes(u, handle):
    ent = u._case_entry(handle)
    return [(b.addr, b.mask, b.data_hex)
            for st in ent.stages for b in st.beats]


def test_rebase_anchor_translation():
    """锚点平移: new = in_addrs[0] + (old − min_old), 保持流间相对布局."""
    u = U280(backend="mock")
    h = u.store_case(SAMPLE_CASE)
    h2 = u.rebase_case_axi(h, in_addrs=[0x1000_0000], out_addrs=[0x9000_0000])
    assert h2 != h
    assert _axi_bases(u, h2, 0, 1) == [0x1000_0000 + b for b in SAMPLE_LDB_BASES]
    assert _axi_bases(u, h2, 2, 1) == [0x9000_0000 + (b - 0x3000)
                                       for b in SAMPLE_STB_BASES]
    # gr_intlv 不改写 (生成器烘焙的 SMC 交错步长)
    f = u._case_entry(h2).stages[0].entries[1].iqfile
    assert all(ins.intlv_addr == SAMPLE_INTLV for ins in f.instructions)
    # vld 位保留
    assert all(ins.value & 1 for ins in f.instructions)


def test_rebase_original_immutable():
    """仓库原件逐字节不动; 两次从原件派生结果完全一致."""
    u = U280(backend="mock")
    h = u.store_case(SAMPLE_CASE)
    before = _all_beats_bytes(u, h)
    h2 = u.rebase_case_axi(h, in_addrs=[0x1000_0000], out_addrs=[0x9000_0000])
    h3 = u.rebase_case_axi(h, in_addrs=[0x1000_0000], out_addrs=[0x9000_0000])
    assert _all_beats_bytes(u, h) == before          # 原件不动
    assert _axi_bases(u, h, 0, 1) == SAMPLE_LDB_BASES
    assert _all_beats_bytes(u, h2) == _all_beats_bytes(u, h3)  # 派生可复现
    # 无 AXI 的 stage 在两句柄间共享 (只读, 不复制)
    e1 = u._case_entry(h).stages[1]
    e2 = u._case_entry(h2).stages[1]
    assert e1 is e2


def test_rebase_no_args_returns_same_handle():
    """不传地址 = 无更新需求, 返回原句柄."""
    u = U280(backend="mock")
    h = u.store_case(SAMPLE_CASE)
    assert u.rebase_case_axi(h) == h


def test_rebase_partial_addrs():
    """只传 in 或只传 out: 只 patch 对应一侧."""
    u = U280(backend="mock")
    h = u.store_case(SAMPLE_CASE)
    h2 = u.rebase_case_axi(h, in_addrs=[0x2000_0000])
    assert _axi_bases(u, h2, 0, 1) == [0x2000_0000 + b for b in SAMPLE_LDB_BASES]
    assert _axi_bases(u, h2, 2, 1) == SAMPLE_STB_BASES   # stb 未动
    with pytest.raises(U280Error, match="in_addrs 为空"):
        u.rebase_case_axi(h, in_addrs=[])


def test_rebase_axi_rebase_override():
    """axi_rebase 显式逐指令基址覆盖锚点规则 (多输入算子逃生舱)."""
    u = U280(backend="mock")
    h = u.store_case(SAMPLE_CASE)
    bases = [0x5000_0000 + i * 0x1000_0000 for i in range(5)]
    h2 = u.rebase_case_axi(h, axi_rebase={27: bases})
    assert _axi_bases(u, h2, 0, 1) == bases
    with pytest.raises(U280Error, match="不是 AXI 通道"):
        u.rebase_case_axi(h, axi_rebase={26: bases})
    with pytest.raises(U280Error, match="5 条指令|实际有"):
        u.rebase_case_axi(h, axi_rebase={27: bases[:3]})


def test_rebase_axi_intlv_override():
    """axi_intlv 显式逐指令改写 gr_intlv (OEM 实证布局: intlv=per-SMC chunk);
    可与 axi_rebase 叠加于同一指令, 原件不动."""
    u = U280(backend="mock")
    h = u.store_case(SAMPLE_CASE)
    intlvs = [0x100, 0x800, 0x800, 0x800, 0x800]
    h2 = u.rebase_case_axi(h, axi_intlv={27: intlvs})
    assert h2 != h
    f = u._case_entry(h2).stages[0].entries[1].iqfile
    assert [ins.intlv_addr for ins in f.instructions] == intlvs
    # base 未动 (没传 base 类参数)
    assert [ins.base_addr for ins in f.instructions] == SAMPLE_LDB_BASES
    # 原件不动
    f0 = u._case_entry(h).stages[0].entries[1].iqfile
    assert [ins.intlv_addr for ins in f0.instructions] == [SAMPLE_INTLV] * 5

    # 与 axi_rebase 叠加: 同一指令 base+intlv 同时改写, 其余位不动
    wins = [0x1000_0000 * (k + 1) for k in range(5)]
    h3 = u.rebase_case_axi(h, axi_rebase={27: wins}, axi_intlv={27: intlvs})
    f3 = u._case_entry(h3).stages[0].entries[1].iqfile
    keep = ~((FIELD_MASK40 << GR_BASE_BIT_LO) | (FIELD_MASK40 << GR_INTLV_BIT_LO))
    for o, n in zip(f0.instructions, f3.instructions):
        assert (o.value & keep) == (n.value & keep)
    assert [ins.base_addr for ins in f3.instructions] == wins
    assert [ins.intlv_addr for ins in f3.instructions] == intlvs
    # beats 与指令值一致
    for ins in f3.instructions:
        ram = {}
        for b in ins.beats:
            d = bytes.fromhex(b.data_hex)
            for i in range(16):
                if (b.mask >> i) & 1:
                    ram[b.addr + i] = d[15 - i]
        bs = bytes(ram.get(a, 0) for a in range(f3._lo, f3._hi + 1))
        assert int.from_bytes(bs, "little") == ins.value

    with pytest.raises(U280Error, match="不是 AXI 通道"):
        u.rebase_case_axi(h, axi_intlv={26: intlvs})
    with pytest.raises(U280Error, match="5 条指令|实际有"):
        u.rebase_case_axi(h, axi_intlv={27: intlvs[:3]})
    with pytest.raises(U280Error, match="gr_intlv 超出 40b"):
        u.rebase_case_axi(h, axi_intlv={27: [1 << 40] * 5})


def test_rebase_beat_bytes_actually_patched():
    """patch 真正落进 beat 字节: 重编码后指令值 = 新 base, 其余位不动."""
    u = U280(backend="mock")
    h = u.store_case(SAMPLE_CASE)
    orig = u._case_entry(h).stages[0].entries[1].iqfile
    h2 = u.rebase_case_axi(h, in_addrs=[0x1000_0000])
    new = u._case_entry(h2).stages[0].entries[1].iqfile
    keep = ~(FIELD_MASK40 << GR_BASE_BIT_LO)
    for o, n in zip(orig.instructions, new.instructions):
        assert (o.value & keep) == (n.value & keep)   # 除 gr_base 外逐位不动
        assert n.base_addr == o.base_addr + 0x1000_0000
        # beats 与指令值一致 (按 beat->ram 映射重建)
        ram = {}
        for b in n.beats:
            d = bytes.fromhex(b.data_hex)
            for i in range(16):
                if (b.mask >> i) & 1:
                    ram[b.addr + i] = d[15 - i]
        bs = bytes(ram.get(a, 0) for a in range(new._lo, new._hi + 1))
        assert int.from_bytes(bs, "little") == n.value


# ---------------------------------------------------------------------------
# launch_case: 逐 stage 装载执行 (mock 记录 packer/START)
# ---------------------------------------------------------------------------


def test_launch_case_mock_full_flow():
    """mock 全流程: store -> rebase -> launch; packer 顺序 == data_list 序,
    每 stage 一次 START 且 IQ_EN == vld 推导掩码."""
    u = U280(backend="mock")
    h = u.store_case(SAMPLE_CASE)
    u.init_device()
    counts = u.launch_case(h)
    assert counts == [20, 289, 8]
    ent = u._case_entry(h)
    expect_addrs = [b.addr for st in ent.stages for b in st.beats]
    assert [a for a, _, _ in u._mock_packer_log] == expect_addrs
    assert [(m, s) for m, s in u._mock_start_log] == \
        [(m, 0) for m in SAMPLE_MASKS]


def test_launch_case_uses_patched_beats():
    """launch_case 装载的是 rebase 后句柄的 patch 副本 (gr_base 已平移)."""
    u = U280(backend="mock")
    h = u.store_case(SAMPLE_CASE)
    h2 = u.rebase_case_axi(h, in_addrs=[0x1000_0000], out_addrs=[0x9000_0000])
    u.init_device()
    u.launch_case(h2)
    ent = u._case_entry(h2)
    expect = [b.data_hex for st in ent.stages for b in st.beats]
    got = [bytes(d).hex() for _, _, d in u._mock_packer_log]
    # packer 收到的小端字节 = data_hex 反转
    assert got == [bytes.fromhex(x)[::-1].hex() for x in expect]


def test_launch_case_rejects_unsupported_channel():
    """stage 使能本 build 未实现的通道时, launch 即报错不闷声挂批."""
    u = U280(backend="mock")
    h = u.store_case(SAMPLE_CASE)
    u.init_device()
    # 本 build 实测可写位图 (2026-10-12 探测): 类型 0-66/68-70/92/93
    u._iq_en_supported = 0x0000000030000077FFFFFFFFFFFFFFF
    # sample stage1 含通道 68/69/70, 落在位图内; 人为砍掉 68 验证拦截
    u._iq_en_supported &= ~(1 << 68)
    with pytest.raises(U280Error, match="未实现的通道"):
        u.launch_case(h)


# ---------------------------------------------------------------------------
# Mock 后端 / 真实驱动边界
# ---------------------------------------------------------------------------


def test_mock_roundtrip():
    """mock: init -> h2c -> c2h 数据完整往返."""
    with U280(backend="mock") as u:
        src = u.in_addrs[0]
        payload = bytes(range(256)) * (1 << 12)  # 1MB
        u.h2c(payload, src, len(payload))
        assert u.c2h(src, len(payload)) == payload


def test_mock_ctx_idempotent():
    """重复 init / close 幂等, with 语法不抛; close 不清 case 仓库."""
    u = U280(backend="mock")
    h = u.store_case(SAMPLE_CASE)
    u.init_device(); u.init_device()
    u.h2c(b"abc", 0, 3)
    u.close(); u.close()
    with pytest.raises(U280Error, match="设备未初始化"):
        u.c2h(0, 1)
    assert u.case_stages(h)[0]["n_beats"] == 20   # 仓库不随 close 丢失


def test_xdma_init_fails_gracefully_without_board():
    """真实后端已实现; 在缺 /dev/xdma0_* 的机器上 init_device 抛 U280Error."""
    u = U280()  # 默认 backend="xdma"
    with pytest.raises(U280Error, match="打开 U280 设备失败"):
        u.init_device()

    # init 失败即未 ready, 后续调用也应在 _check_ready 处拦截
    with pytest.raises(U280Error, match="设备未初始化"):
        u.h2c(b"x", 0, 1)


# ---------------------------------------------------------------------------
# IQFile: case 时序交付格式解析 (launch_iq 回归基线路径)
# ---------------------------------------------------------------------------


def _make_iq_file(tmp_path, iq_id=27, n_inst=1, gr_base=0x1234567890,
                  gr_intlv=0xABCDEF1234, bstart=240, bend=259):
    """合成一份 iq_inst_*.txt (两 beat 一条指令), 返回路径."""
    lo = IQ_WINDOW_BASE + bstart
    v = 0x5 | (gr_base << GR_BASE_BIT_LO) | (gr_intlv << GR_INTLV_BIT_LO)
    bs = v.to_bytes(bend - bstart + 1, "little")
    b1, b2 = bs[:16], bs[16:]
    d1 = b1[::-1].hex()
    d2full = bytearray(16)
    for i in range(len(b2)):
        d2full[15 - i] = b2[i]
    d2 = bytes(d2full).hex()
    lines = [f"IQ_ID={iq_id} IQ_BITS=154 IQ_BYTE_START={bstart} "
             f"IQ_BYTE_END={bend} AXI_ALIGN_ADDR=0x0 INST_LINES={n_inst}"]
    for k in range(n_inst):
        lines.append(f"INST={k+1:X} ADDR={lo:X} BEAT=FFFF DATA={d1}")
        lines.append(f"INST={k+1:X} ADDR={lo+16:X} BEAT={0xF << 0:X} DATA={d2}")
    p = tmp_path / f"iq_inst_t_subq0.txt"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_iqfile_parse_and_decode(tmp_path):
    p = _make_iq_file(tmp_path)
    f = IQFile.load(p)
    assert f.iq_id == 27
    assert f.byte_start == 240 and f.byte_end == 259
    assert len(f.instructions) == 1
    ins = f.instructions[0]
    assert ins.inst == 1
    assert ins.base_addr == 0x1234567890
    assert ins.intlv_addr == 0xABCDEF1234
    assert len(f.beats()) == 2


def test_iq_enable_mask(tmp_path):
    a = IQFile.load(_make_iq_file(tmp_path, iq_id=27))
    b = IQFile.load(_make_iq_file(tmp_path, iq_id=25))
    assert U280.iq_enable_mask([a]) == (1 << 27)
    assert U280.iq_enable_mask([a, b]) == (1 << 27) | (1 << 25)


def test_iqfile_load_missing_header(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_text("INST=1 ADDR=10F0 BEAT=FFFF DATA=" + "00" * 16 + "\n")
    with pytest.raises(U280Error, match="IQ_ID"):
        IQFile.load(p)


def test_axi_slot_ids_constants():
    """rebase 的 patch 对象 = STB_AXI(25)/LDB_AXI(27); 非 AXI 变体不参与."""
    assert AXI_SLOT_IDS == (25, 27)
