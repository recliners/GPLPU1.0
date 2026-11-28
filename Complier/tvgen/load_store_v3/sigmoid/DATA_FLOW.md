# Sigmoid L-C-S 数据流全景

把 sigmoid 在 load_store_v3 框架下从 DDR → UR → Compute → DDR 的完整数据流整理成一张图，便于定位"哪一段错了"。

---

## 1. 三个 Stage 各干什么（宏观）

| Stage | 名字 | 干什么 | 产生什么 IQ | 数据流向 |
|-------|------|--------|--------------|-----------|
| stage_0 | Load | 从 DDR 把 4 个输入段搬到 UR 对应 bank | LDB ×4 + LDBAXI ×4 | DDR → UR bank1/2/4/7 |
| stage_1 | Compute | 跑 P0+P1+P2 三相合并微码，出 sigmoid(x) fp16 @ bank3 | ~24 个 IQ（fpadd/fpmul/fptofp/intadd/inttofp/logic/rtovr/ur_r/ur_w）| UR 内部搬运/计算 |
| stage_2 | Store | 把 bank3 前 wc 个 word 搬回 DDR | STB ×1 + STBAXI ×N | UR bank3 → DDR store_base |

每 stage 之间靠 `SMI_RDI_IQSID` + `intr` 握手串行推进，TB 负责按 stage 切 IQ 文件集。

---

## 2. 数据存在哪里（每类介质的角色）

| 介质 | 角色 | 谁写 | 谁读 |
|------|------|------|------|
| **DDR/HBM** | 长久的输入 + 最终输出 | gen_sigmoid_lsu_case 通过 hbm_init/*.hex 预写；stage_2 硬件写 store 段 | stage_0 硬件读 |
| **UR bank1..7** | 每 SMC 的片上 scratch (256 行 × 16B / bank）| stage_0 通过 LDB/LDBAXI 从 DDR 灌入；stage_1 内部 P0/P1/P2 通过 ur_w* IQ 覆写 | stage_1 通过 ur_r* IQ 读；stage_2 通过 STB 读 bank3 |
| **Golden 文件** | host 侧用同样算法 reference 出的 fp32/fp16 结果 | gen_sigmoid_lsu_case.cpp 写 *.golden | verify_ddr_v3.py + compare_ur 读 |

---

## 3. Bank 布局（sigmoid 专用）

每个 SMC 有独立 UR，8 bank × 256 行 × 16B。sigmoid 用到的 bank：

| Bank | 内容 | 来源 | 消费方 | word 数 |
|------|------|------|--------|---------|
| **bank0** | Exp k/scale scratch（运行时） | P1 内 ur_w 写 | P1 内 ur_r 读 | runtime |
| **bank1** word0..4 | Remez 系数 c4..c0 fp16（broadcast 4 lane）| HBM coeff 段 | P1 ur_r1 | 5 |
| **bank2** word0..7 | 初始 fp16 x（LDB 灌入）；Phase0 末被 fp32 -x **覆盖** | HBM input 段（LDB）+ Phase0 ur_w 覆写 | P0 ur_r0 读 fp16；P1 ur_r0 读 fp32 | 8 |
| **bank3** word0..7 | Phase1 写 fp32 e^{-x}；Phase2 末被 fp16 sigmoid(x) **覆盖**；最终 stage_2 STB 从这个 bank 读走 | P1 ur_w / P2 ur_w | P2 ur_r / stage_2 STB | 8 |
| **bank4** word0..13 | Exp 14-word 常数表；word8=2.0、word9=0x7EF311C7 是 sigmoid 覆写的保留槽 | HBM other 段 | P1/P2 ur_r1 | 14 |
| **bank5** word0+ | Phase0 的 tmp：fp32 x（fp16→fp32 upcast 的中间）→ Phase2 用作 denom = 1+e^{-x} | P0/P2 ur_w | P0/P2 ur_r | 8 |
| **bank6** word0+ | Phase2 Newton 迭代的 x_new（kBankNewton） | P2 ur_w | P2 ur_r | 8 |
| **bank7** word0 | fp16 -1.0 broadcast（Phase0 的 FPMUL 乘数）+ fp32 y 备选（kBankFp32Y，未用） | HBM negone 段 | P0 ur_r1 | wc=2（实际只用 word0，第二 word 是 brst=0 规避的冗余） |

HBM 段按 `std::map` key 字典序排（coeff → input → negone → other → store），每段 4KB 对齐（bulk 模式）。对 sigmoid wc=8：

| 段名 | bank | HBM 起始 byte | 长度（byte）| LDBAXI brst |
|------|------|---------------|-------------|-------------|
| coeff  | 1 | 0      | 5×16 = 80   | 4 |
| input  | 2 | 4096   | 8×16 = 128  | 7 |
| negone | 7 | 8192   | 2×16 = 32   | 1 |
| other  | 4 | 12288  | 14×16 = 224 | 13 |
| store  | 3 | 16384  | 8×16 = 128  | 7 |

（LDBAXI brst = wc-1；wc=2 是用来规避 wc=1 的 brst=0 死锁）

对应 meta_v3.json：
```json
{"inputs":[
  {"name":"coeff",  "byte_base":0,     "words":5,  "word_offset":0},
  {"name":"input",  "byte_base":4096,  "words":8,  "word_offset":0},
  {"name":"negone", "byte_base":8192,  "words":2,  "word_offset":0},
  {"name":"other",  "byte_base":12288, "words":14, "word_offset":0}
 ], "out_bank":3, "out_words":8, "store_byte_base":16384}
```

---

## 4. 每个 Stage 的 IQ 明细 + 数据怎么存

### Stage_0: Load（4 条 LDB + 4 条 LDBAXI，一一对应）

**LDB（IQ_ID=26, 56b payload）字段（code 占 bit 0..55，不含 50b 包装头）**：
| 字段 | bits | 含义 |
|------|------|------|
| vld           | [0]      | 有效位 |
| ur_addr       | [15:1]   | (bank<<12)\|(word_idx<<4)，见 compose_ur_addr |
| ur_wr_line_cnt| [23:16]  | 本次写入的 word 行数 |
| line_byte_cnt | [32:24]  | 每行字节数（0xF = 16B） |
| line_stride   | [38:33]  | 行步长（=1） |
| const         | [44:39]  | 未用 =0 |
| pre_fill      | [45]     | 未用 =0 |
| post_fill     | [46]     | 未用 =0 |
| inst_id       | [50:47]  | 序号 |
| smc_id_en     | [55:51]  | 5-bit SMC 使能（7 = bit[2:0] → SMC0..7） |

**LDBAXI（IQ_ID=27, 104b payload）**：
| 字段 | bits | 含义 |
|------|------|------|
| vld             | [0]      | 有效位 |
| first_byte_strb | [4:1]    | =0 |
| last_byte_strb  | [8:5]    | =0 |
| brst            | [12:9]   | **AXI burst 拍数 N 用 N-1，禁止=0（会死锁，lsu_op_base.cpp:40）** |
| gr_base_addr    | [52:13]  | 全局 DDR 起始 byte 地址（40b） |
| gr_intlv_addr   | [92:53]  | 交织位 = 0x10000000 |
| inst_id         | [96:93]  | 序号 |
| smc_id_en       | [101:97] | =7 |
| tid             | [103:102]| =0 |

实例（seed=42）:
```
inst[0] coeff:  LDB.{ur_addr=0x1000, cnt=5, smc=7}  LDBAXI.{gr_base=0x0,     brst=4,  intlv=0x10000000}
inst[1] input:  LDB.{ur_addr=0x2000, cnt=8, smc=7}  LDBAXI.{gr_base=0x1000,  brst=7,  intlv=0x10000000}
inst[2] negone: LDB.{ur_addr=0x7000, cnt=2, smc=7}  LDBAXI.{gr_base=0x2000,  brst=1,  intlv=0x10000000}
inst[3] other:  LDB.{ur_addr=0x4000, cnt=14, smc=7} LDBAXI.{gr_base=0x3000,  brst=13, intlv=0x10000000}
```

执行完 stage_0：
- UR bank1 word0..4 = Remez c4..c0 fp16 broadcast
- UR bank2 word0..7 = fp16 x (0, 1, -1, 4, -4, 8, -8, 2, 后续随机）
- UR bank7 word0..1 = fp16 -1.0 broadcast
- UR bank4 word0..13 = 常数表 fp16 broadcast

### Stage_1: Compute（P0+P1+P2 cycle 平移合并成一条 body）

**P0 (30 cycle)** — fp16→fp32 + ×(-1):
1. FPtoFP: 读 bank2[word] fp16 → 写 bank5[word] fp32 （上 cast）
2. FPMUL: 读 bank5[word] × bank7[0] (-1.0) → 写 bank2[word] fp32 （覆盖 fp16 原值）

**P1 (115 cycle)** — Exp（参照 exp 算子）:
读 bank2 fp32 -x → 计算 e^{-x} → 写 bank3 fp32

**P2 (125 cycle)** — postprocess:
1. FPADD: 读 bank3 (e^{-x}) + bank4@4 (1.0) → 写 bank5 (denom = 1+e^{-x})
2. INTADD 读 bank5, 配合 bank4@9 (magic 0x7EF311C7) → 得 Newton 初值 x0
3. FPMUL/FPADD ×2 轮 Newton: x ← x*(2 - d*x) → 写 bank6 (kBankNewton)
4. FPtoFP: 读 bank6 fp32 → 写 bank3 fp16 （覆盖）

**Stage_1 IQ 文件清单（24 个）**:
```
ur_r0/r1/r2（ur 读）  ur_w0/w1（ur 写）
fpmul fpadd fptofp fptoint inttofp intadd logic
rtovr-0..rtovr-13 rtovr-35 rtovr-36（共用 register-to-vr 回写）
```

### Stage_2: Store（1 条 STB + N 条 STBAXI）

**STB（IQ_ID=24, 50b）** 读 UR bank3 → 内部 store buffer：
```
vld=1 ur_addr=0x3000 (bank3@0) ur_rd_line_cnt=8 line_byte_cnt=0xF line_stride=1 smc_id_en=7 tid=2
```

**STBAXI（IQ_ID=25, 102b）** 把 store buffer 通过 AXI 写回 DDR：
```
vld=1 brst=7 gr_base=0x4000 (store_byte_base) gr_intlv=0x10000000 smc_id_en=7
```

写完后 DDR 地址 0x4000..0x407F 应该是 fp16 dest_low sigmoid(x)。

---

## 5. 数据流总图

```
[host gen]
  ├── hbm_init/memory_init*.hex
  │     ├── @0      coeff bank1  (Remez c4..c0)
  │     ├── @4096   input bank2  (fp16 x)
  │     ├── @8192   negone bank7 (fp16 -1)
  │     └── @12288  other bank4  (const 表)
  └── golden/golden.hex (sigmoid(x) fp16 dest_low)
        │
        ▼ stage_0 (LDB/LDBAXI)
  ┌────────────────────────────┐
  │ UR (per SMC)               │
  │  bank1 ← coeff (5 words)   │
  │  bank2 ← input (8 words)   │
  │  bank7 ← negone (2 words)  │
  │  bank4 ← other (14 words)  │
  │  bank0/3/5/6 = 0           │
  └────────────────────────────┘
        │
        ▼ stage_1 (compute merged 3-phase)
  ┌─────────────────────────────────────────────────────────┐
  │ P0: bank2(fp16 x) ──> bank5(fp32 x) ──> bank2(fp32 -x)  │
  │                      (FPtoFP)         (FPMUL ×-1)       │
  │ P1: bank2(fp32 -x) ────────────────> bank3(fp32 e^{-x}) │
  │                      (Exp merged)                       │
  │ P2: bank3(fp32 e^{-x}) ──> bank5(denom) ──> bank6(newton)
  │      ──> bank3(fp16 sigmoid) (FPtoFP 终)                │
  └─────────────────────────────────────────────────────────┘
        │
        ▼ stage_2 (STB/STBAXI)
  ┌────────────────────────────┐
  │ UR bank3 → DDR @0x4000     │
  └────────────────────────────┘
        │
        ▼
  [verify]  vs golden/golden.hex, fp16 rel tolerance
```

---

## 6. 当前观察到的中间态（seed=42，当前 failing 跑次）

跑完 stage_0/1/2 后 UR 实况（dbg dump smc_0）：

| bank | 内容（按 fp32 / fp16lo 解读） | 期望值 | 是否对 |
|------|--------------------------------|--------|--------|
| bank2 word0..1 | 仍是 fp16 x（0x0000bc00 / 0x8000bc00 ...）| 应被 Phase0 覆写成 fp32 -x | **❌ P0 的 FPMUL 写没生效** |
| bank3 word0 | fp32 ≈ {denormal, +1.004, -1.004, +4.015} 每 lane 低 16 = 0x7e00 污染 | Phase1 后应为 fp32 e^{-x}；Phase2 后应为 fp16 sigmoid | **❌ 既不是 e^{-x} 也不是 sigmoid** |
| bank5 word0..7 | 全部 fp16 +1.0 broadcast | P0 末应含 fp32 x；P2 中应含 denom | **❌ 完全是 P2 写出的"1.0+0"形态**（暗示 e^{-x}=0）|
| bank6 | fp32 NaN | P2 写完应是 newton x | **❌** |
| bank7 word0 | fp16 -1.0 broadcast ✓ | -1.0 | ✓ |
| bank1 word0..4 | Remez c4..c0 fp16 broadcast ✓ | 系数 | ✓ |
| bank4 word0..13 | 常数表 ✓ | 常数表 | ✓ |

DDR （读回 store 段） = bank3 原样 = 污染 fp32。

**判读**：LDB/LDBAXI 把输入正确灌进了 UR（bank1/2/4/7 的初值都对），但 stage_1 的三相微码没有按预期写 bank2/bank3/bank5/bank6。要么 compute IQ 没被真正触发，要么 IQ 里的 ur_addr 指向错的 bank。

---

## 7. 下一步排查方向（给用户参考）

按"从外往里"的顺序：
1. **先确认 stage_1 的 IQ 是否真的被 issue**：看 smsim log 里 stage_1 有没有跑满 body_total=270 cycle × steps=8 的时间。
2. **核对 compute IQ 的 ur_r/ur_w 地址是否和 LDB 写入的 bank 对齐**：例如 P0 FPtoFP 读 ur_addr=(2<<12)|0=0x2000 (bank2)，写 ur_addr=(5<<12)|0=0x5000 (bank5)；检查 rtl 侧 bank5 是不是真的在 stage_1 中途被写过 fp32 x。
3. **最简单的方法**：让 stage_1 只跑 Phase0（用 SIGMOID_ONCHIP_UPCAST=0 走 host 路径就跳过），看单独 P0 跑完 bank2 是否从 fp16 x 变 fp32 -x。由此判定是 P0 没跑，还是 P1/P2 把 P0 的结果给清了。
4. 用 dbg_ur_dump.py + 各 bank dump 逐 phase 对应 debug。

（见 sigmoid/ 下 `dbg_decode.py` 解 IQ 字段、`dbg_ur_dump.py` 看 UR dump)

---

## 错误日志

### [2026-09-01] LDBAXI brst=0 死锁（已修）

**现象**：sigmoid stage_0 smsim exit=8, `[ERR] smi_wait_and_clear_intr timeout after 500000 cycles`，`active_en=0x0c000000`（IQ26+IQ27 已使能），`done_bitmap=0`，`glue_busy=1`。mul 同样结构 460 cycle 完成，sigmoid 永远不完。

**根因**：`lsu_op_base.cpp::bulk_burst_segments(N)` 对 `full==0 && N==1` 走早退分支 `{1,1,0}` → `brst = N-1 = 0`。但 lsu_op_base.cpp:40 注释明确"单拍 burst 会让 LDBAXI 卡住"。exp 最小 wc=5（brst=4）从未踩到；mul/exp 都没 wc=1 的输入。sigmoid 的 negone (bank7, wc=1) 是首个触发此 bug 的用例。

**修法**（不动共用代码，最小侵入）：`sig_lsu_op.cpp` 里 `kBank7NegOneWords` 1→2，HBM 布局因 4KB 对齐不变。仿真验证 stage_0 通过、三 stage 完成、smsim_rc 不再是 timeout。

### [2026-09-01] stage_1 compute 结果异常（根因初步定位）

**测试脚本**: `dbg_check_stage0.py`（见 sigmoid/ 下），原理是比对 HBM 初始化数据 vs RTL 仿真后 UR dump。

**stage_0 验证结果**（期望 bank1/4/7 精确一致，因为它们只被 LDB 写）：
```
coeff    bank1 wc= 5 base=0x0     -> OK (5/5 word)
negone   bank7 wc= 2 base=0x2000  -> OK (2/2 word)
other    bank4 wc=14 base=0x3000  -> OK (14/14 word)
```
✅ **stage_0 Load 完全正确**（LDB/LDBAXI 编码、bank 映射、字节序、burst、smc_id_en 全对）。

**bank2 (input) 8 word 全部不同** —— 这正是 Phase0 FPMUL 覆写的位置，所以不同是预期。但模式揭示了 stage_1 的状态：

```
expected w0 (fp16 lanes): {0, 1, -1, 4}
got      w0 (fp16 lanes): {0, -1, -1, -8192}
got      w0 (fp16 hi16 ): {0,  0, -0, tiny}
got      w0 (fp32)      : {0, 6.7e-41, -6.7e-41, 2.7e-40}  = denormal 垃圾
```

- lane0: 0 → 0 ✓ (FPMUL ×-1 还是 0)
- lane1: 1 → -1 ✓ (FPMUL ×-1 正确)
- lane2: -1 → -1 ✗（应是 +1）
- lane3: 4 → -8192 ✗（应是 -4）

**且所有 lane 都是 fp16 格式，不是 fp32**。Phase0 FPMUL 按 sigmoid_op.cpp:531-532 `para_src_precision_is_32b=true, para_dst_precision_is_32b=true` 应输出 fp32 格式。

**推断**：Phase0 FPMUL 的【lane0/lane1】生效了且是 fp16 格式（不是 fp32）；【lane2/lane3】结果异常（垃圾）。bank5 全是 fp16 +1.0 而非 fp32 x，提示 FPtoFP 的 upcast 结果就是错的。

**可能根因**:
1. 某条 IQ 的 fptofp 或 fpmul 的 src/dst_precision 字段与 RTL 期望不匹配（比如 dest_low 的高 16 位没被正确清 0）
2. upper_cast 或者 ×(-1) 只有一半 lane 工作（类似 32-bit vs 16-bit 的 lane 宽度不对齐）
3. sched 里某个 IQ 覆盖了前面 IQ 的结果

**下一步**: 用同款脚本 / 单测跑 Phase0 单独看 bank5 是不是 fp32 x；对照 sigmoid_op.cpp 里 `pack_cru_fptofp`/`pack_cru_fpmul` 的输出编码。


**现象**：stage_0/1/2 全部 done，verify_ddr_v3 FAIL: `golden=00003bdb0000344e000039d900003800` vs `ddr=40807e00bf807e003f807e0000007e00`。UR dump (注意：后文 `dbg_check_stage0.py` 测试后，此表被更细致的分析更新）：

| bank | 期望 | 实际 |
|------|------|------|
| bank2 word0..1 | fp32 -x（P0 FPMUL 覆写后） | fp16 x 原值（0x0000bc00 / 0x8000bc00 ...） |
| bank3 word0.. | fp16 sigmoid(x) dest_low | 污染 fp32 {≈0, +1.004, -1.004, +4.015, ...} 每 lane 低 16 = 0x7e00 |
| bank5 word0.. | P0 中段 fp32 x / P2 denom | 全 fp16 +1.0 broadcast (0x00003c00) |
| bank6 word0   | P2 Newton x | fp32 NaN (0x7fc00000) |
| bank1/4/7      | coeff/const/-1 正确灌入 | ✓ |

**推断**：LDB/LDBAXI 正确（bank1/2/4/7 初值对）、STB/STBAXI 也按预期搬运（DDR=错误的 bank3），问题集中在 stage_1 的 24 个 compute IQ。

**候选根因**:
- A. Stage_1 IQ 编码错（sched 平移、addr_inc、outer_loops 错位），RTL 读错 bank
- B. RTL 侧某个 SMI 通道不认某个 IQ id（multi-stage 下发通路问题）

**排查方向**: 用 `dbg_check_stage0.sh` 单独 dump stage_0 后 UR 状态；再单独跑 Phase0-only 看 bank5/bank2 是否变 fp32。

### [2026-09-01] ur_w0 IQ 全解码 — 编码正确，RTL 行为不符

**方法**：手动按 `exp_iq_utils.h::ur_write_code` 编码 `1|(bank<<1)|(addr<<4)|(wbe<<12)|(smc_id_en<<28)` 解码 `smi_iq_inst/stage_1/iq_ur-w0.hex`。code 在低 32 bit，wrapper header 在高 32 bit（`vld/jump/dly/cond/loops/embed/embed_end/inc/inc_embed`），**不需要再做 `>>50` 移位**（`pack_instruction` 已把 header 左移 code_bits）。先前推导的 `024000e0008000000000 = bank0 + EMBED init` 是误判——这条 inst 实际 en=0（NOP）。

**解码后的 ur_w0 写序列**（只列 en=1 的 inst，按发射顺序）：

| inst | bank | addr | wbe | smc | 对应 Phase（sigmoid_op.cpp + exp merged）|
|---|---|---|---|---|---|
| [2]  | 5 | 0 | 0xffff | 7 | P0: FPtoFP 上 cast → `kBankDenom=5` (tmp fp32 x) |
| [4]  | 2 | 0 | 0xffff | 7 | P0: FPMUL ×(-1) → `kBankExpIn=2` |
| [6]  | 0 | 0 | 0xffff | 7 | **EXP merged 常数** (`stage0_exp` 内 bank0) |
| [8]  | 1 | 5 | 0xffff | 7 | **EXP merged 常数**@c5 |
| [10] | 3 | 0 | 0xffff | 7 | **EXP stage out: e^{-x} → `kBankExpOut=3`** |
| [12] | 5 | 0 | 0xffff | 7 | P1.5: e^{-x} + 1 → `kBankDenom=5` |
| [14] | 6 | 0 | 0xffff | 7 | P1.5: intadd magic → `kBankNewton=6` |
| [16] | 6 | 0 | 0xffff | 7 | P1.5: Newton iter1 写 x |
| [18] | 6 | 0 | 0xffff | 7 | P1.5: Newton iter2 写 x |
| [20] | 3 | 0 | 0xffff | 7 | P1.5 final: FPtoFP → `kBankExpOut=3`(fp16 dest_low) |

10 个写 inst 全部和 `sigmoid_op.cpp` + `exp_op.cpp` 的 sports schedule 一一对应。**IQ 层完备正确**。

**结论反转**：先前怀疑"IQ 里 ur_addr 编码错 bank"，现在否定 — IQ 完全正确。问题必然在 RTL 侧事实写入没有走到 IQ 指定的 bank/数据。

**新的疑点**：
- UR dump 显示 bank3 内容是 fp32 x (= 原始输入），但 IQ 期望 Phase1 EXP 写 e^{-x}、最后 Phase1.5 用 FPtoFP 写 fp16 sigmoid。两者**都没有生效**到 bank3。
- 但 bank2 lane0/1 的 ×(-1) 值又部分正确 — FPMUL 至少跑了一次。
- bank6 = NaN 提示 Newton 把 0 当作 x 算（1/0 → NaN）；对应 bank5 读出的 e^{-x}+1 其实是 0，即 Phase1 EXP 也写了 0 / 没写。

**候选**:
1. bank3 的 ur_addr `(3<<12)|0` 与 RTL 写入所期望的 ur_addr 不完全一致 — 比如 RTL 端要求额外 smc_id_en 偏移在 compute 自己的 ur 地址里。已确认 IQ 里 smc_id_en=7（即全使能 0b00111？bit28..32 = 0b111），与 stage_1 期望 `smc_id_en=1` 不符。看 [sigmoid_op.cpp:547](op/sigmoid/sigmoid_op.cpp#L547) 用 `get_smc_id_en(req)` 取，可能它在 LSU 路径被错设。
2. RTL 实际把 IQ [2] 写到 bank5 的 fp32 x **被 IQ [6]/[8]/[10] 覆盖**（EXP 内 bank0/1 的写穿到 bank5/3？不太可能，IQ 字段明确）。
3. EXP merged-in（复用 `ExpOp::compile_merged`）与 LSU 的 compose_ur_addr 命名空间不齐 — compute IQ 的 bank 通过 `bank<<1` 编进 code，RTL 解出来 bank 后又经过一次 `(bank<<12)|(word<<4)` 转物理地址，若 RTL 对 EXP 内嵌的 bank1@5 用了错的映射，就会污染别的 bank。

### [2026-09-01] UR 全 bank dump 定位 — 至少 2 类独立 bug

跑了 `python3 sigmoid/dbg_check_stage12.py --smc 0` + 手写 hexdump 解析每 bank 每 word。整理如下。

**bank 全状态 (smc_0, stage 末 done)**

| bank | 用途（sigmoid 定义） | stage_0 LDB 写入 | UR dump 实际 | 判断 |
|---|---|---|---|---|
| bank0 | EXP preprocess r_bank=0 (Horner acc 暂存） + k_scratch@(0,200,201) | 无 | 全 0 | **bug-A**:EXP preprocess 的 `ur_write_code(para_r_bank=0, addr=0)` IQ[6] 发射了，但 bank0 保持 0 |
| bank1 | coeff Remez c4..c0 @0..4 + EXP scale word @5 | 0..4 fp16 broadcast c4..c0 | 0..4 ✓; @5 = +Inf (0x7c00) fp16 | **bug-B**:EXP 期望写浮点 scale word (fp32 2^k 或 int k)，实际是 fp16 +Inf。EXP merged 把 int k 写成 fp16 dest_low 了？ |
| bank2 | Phase0 in fp16 / Phase1 in fp32 -x | fp16 x @0..7 全对 | lane0/1 `hi=0x8000/0x0000, lo=0xbc00` ✓-1=fp16(-1)；但 lane2/3 是 0x0000bc00/0x00000000 （期望 +1,-4) | Phase0 FPMUL 只有一半 lane 生效且结果 fp16 不是 fp32 |
| bank3 | output (EXP write e^-x, Phase1.5 final write fp16 dest_low) | 无（该 bank 空） | `hi16=fp32 x header, lo16=0x7e00(fp16 NaN)` broadcast 形态 | **bug-C**:Phase1 EXP 没往 bank3 写 e^-x;Phase1.5 final FPtoFP `dest_low` 把 `(src 高 16 bit) | (fp16_NaN_lo16)` 写进 bank3（因为 src bank6=NaN) |
| bank4 | kBankConstOne@4=1.0, kBankConstTwo@8=2.0, kBankConstMagic@9=fp32 0x7EF311C7 | word0..13 fp16 dest_low | word4 = fp16 1.0 ✓; word8 = fp16 2.0 ✓; **word9 = fp16 0x11C7 = 0.000705** | **bug-D**:`generate_hbm_data` 把 magic 0x7EF311C7 当 fp32 写入（应是 32-bit word)，但 LSU 用 dest_low fp16 打包 → UR 只有低 16 bit 0x11C7，其他 16 bit 是 0。intadd magic 读取后得到 denormal,Newton 输出 NaN |
| bank5 | kBankDenom=5:Phase0 tmp fp32 x / Phase1.5 denom | 无 | 全 `0x00003c00` = fp16 +1.0 broadcast (dest_low) | P0 FPtoFP dst=bank5 期望 fp32 x，但写入的是 +1 broadcast；这暗示 FPtoFP 写格式不对，**或 INTERPRET 错了写入端口** |
| bank6 | kBankNewton | 无 | 0x7fc00000 NaN broadcast fp32 | Phase1.5 magic 读到 NaN → x0=NaN；与 bug-D 一致 |
| bank7 | kBankNegOne = -1.0 fp16 broadcast @0 | wc=2 fp16 broadcast -1.0 ✓ | word0/1 ✓ | ✓ |

**结构性不合理，比根因更重要**：EXP merged 期望的"raw x 在 bank2 / output 到 bank3 / r_bank=0 暂存/ log2e_bank=4 / k_scratch_bank=0 / scale_word_base=5"，全部对应 sigmoid_op.cpp 硬编码的 bank map。所以 sigmoid 的 IQ 发射与 EXP 子微码完全自洽。**数据/格式错位的根源在施工层不是调度层**。

**bug-D 是 LSU 侧 fp16 打包错误** — 直接定位到 `sig_lsu_op.cpp` 怎么把 magic 0x7EF311C7 (fp32 constant）塞进 bank4@9。需要改成 fp32 dest 打包，或者 Phase1.5 期望从某个不同的位置/格式读 magic。

**bug-A、bug-B、bug-C 同源**:EXP merged 子 schedule（包括 IQ[6] 写 bank0@0、IQ[8] 写 bank1@5、IQ[10] 写 bank3@0）在 RTL 中产生的形式是 fp16 dest_low 或错位。这些 ur_write IQ 用 `ur_write_code` 编码的 wbe=0xFFFF（全 lane 使能）一致，但**写入内容字节率不对** — 看起来像 FPtoFP 的 16-bit 输出被广播到 dest_low 位置；EXP 期望 32-bit fp32 写到 32-bit lane 全部。

**可能根因**:IQ 里 EXP preprocess/kernel 的 ur write path 期望 src 是 fp32 ALU 结果（fp32→fp32 写 bank)，但实际 RTL 这边的写入 wire 是 fp16。FPtoFP / Horner retime 可能把结果打包错。

**实际观察 bank1@5 = 0x00007c00 (+Inf fp16)**:EXP 的 scale word 应该是 `2^k` fp32 或 int k。fp16 0x7c00 = +Inf。这强烈提示：**EXP 用 fp32 写 bank1@5 时，结果经过 FPtoFP 或类型转换被压成 fp16 高 byte,2^large_k → fp16 +Inf**。也就是 EXP 算出的 k 太大，进 fp16 时溢出成 Inf。

**bank2 lane0/lype 错位**(expected -x fp32, observed fp16 garbage in some lanes)：不是 Phase0 FPMUL 错，而是 **FPtoFP P0 写出错的 fp32 x 到 bank5**,FPMUL 读到错的输入，写出错的 bank2。源头还在于 FPtoFP 的 dest format。

**下步**:
1. （用户可能最想知道）看 `sig_lsu_op.cpp::generate_hbm_data_for_const_table`，确认 `kBankConstMagic` 字节打包 — 是 dest_low fp16 bug
2. 用 exp 单跑（不带 sigmoid）在 RTL 是否复现同样问题 — 如果 EXP 单独也挂，说明是 EXP merged in RTL 的既有 bug；如果 EXP 单独 work,sigmoid path 有什么集成差异
3. 看 `iq/modules/logical_iq.h` 的 iq_id 定义对照 IQ_EN(0,7,8,9) 是不是确实映射 fptofp/fpadd/fpmul/intadd 4 个 execution units，是否有 IQ id 冲突

### [2026-09-01] mul 8-SMC 回归 PASS — 共用脚本未破

`bash run_rtl_test_v3.sh mul --seed 42 --no-rebuild` →
```
smc_0..7 PASS × 8
V3-DDR-VERIFY Summary: pass=8 fail=0 (255 words)
smsim_rc=0 verify_rc=0 OVERALL=PASS
```

**意义**:
- mul `default_compute_desc`: `num_smc=8, smc_id_en=7`，与 sigmoid 完全相同 → 8 SMC 框架 OK
- mul `wc=255` 每 bank；sigmoid `wc=8` 每 bank 都正常 load
- sigmoid 的 8 个 SMC golden **是分别不同的**（word0-2 因 `fixed[8]={0,1,-1,4,-4,8,-8,2}` 相同，word3+ 按 `seed+smc_id*1000` 变化）→ L 端 OK
- 所以 sigmoid 的问题聚焦在 **compute IQ 在 RTL 上的行为**，不是 8-SMC 框架

**下一步（用户定向）**：单独跑 sigmoid compute （不走 LSU)，1000 元素 8 SMC 均匀分布，验证 IQ 是否真能在 RTL 上跑出正确 sigmoid。这需要：
1. 如果复用 `run_rtl_test_v3.sh` 路径 — 属于 L-C-S 全程，不是"单独 C"
2. **新方案**：手工构造一个"UR 预灌 + 仅 stage_1 compute + UR dump"的 case，跳过 LDB/STB，直接验证 compute IQ

### [2026-09-01] compute-only 跑法（规划）

目标 bypass L/S，仅试 C:
1. 手工生成 sigmoid compute IQ（不带 LSU wrapper) — 直接用 `out/test/` 的 `make sigmoid mode-fp16 seed-N`（它 22 个 IQ + golden + ur init）
2. 手工生成 8 份 `memory_initN.hex`(per-SMC 不同 slice) — 用 `generate_hbm_data(smc_id, seed_base+smc_id*1000)`
3. 让 multi-stage TB 触发 **仅 stage_1**
4. dump bank3，核验 golden

不复用 `run_rtl_test_v3.sh` 因为：
- 它强制 stage_0/1/2 三段 L-C-S
- 它 gen 出来的 `data_list_smcN_subq0.txt` 里 LDB 在 stage_0
- 我们只想跑 compute

一个 bypass: 把 sigmoid L-C-S 里 stage_0 LDB 拿掉（IQ r/w port 设为 0 length)，让 bank2/1/4/7 **手动预灌**，然后 stage_1 直接跑。TB 支持 `ur_data/bankN.hex` preload (TB line 250 `g_ur_load_path`)— 但那个 hook 走 data_list 覆盖，需要专门 data_list_inst 文件。

最简单粗暴：用现成 `lsu_op_base::assemble_full_case_multistage()` 生成 LDB 部分（它只生成 data + stage_0 LDB IQ)，再单独生成一份 `smi_iq_inst/stage_compute_only/`，让 TB 只跑这一个 stage。这意味着 stage_count=1 stage_0=compute，没有 L 也没有 S。

TB 脚本 `data_list_inst_subq0.txt` 决定 stage_count — 让我需要覆盖它以配合。

**更等 Explore agent 汇总**。

### [2026-09-02] compute-only RTL 测试跑通 — bug-C 复现, 8 SMC × 125 elem 全 NaN

**新增脚本**:
- `load_store_v3/sigmoid/run_sigmoid_compute_only.py` (主脚本)
- `load_store_v3/sigmoid/run_sigmoid_compute_only.sh` (bash wrapper)

**跑法**:
```bash
./load_store_v3/sigmoid/run_sigmoid_compute_only.sh 1000 42
# 或手动:
python3.12 load_store_v3/sigmoid/run_sigmoid_compute_only.py \
    --elements 1000 --seed 42 --run --verify
```

**机制**:
1. 调 `gen_sigmoid_lsu_case` 生成完整 L-C-S case 到 `_lcs_tmp/`
2. 抽 `smi_iq_inst/stage_1/` (compute) 重命名为 `smi_iq_inst/stage_0/`
3. Python 严格复刻 `sig_lsu_op.cpp::generate_hbm_data` 把 LDB 完成后的 UR 状态
   预灌到 `smc_N/ur_data/bank{0..7}.hex` (bank1=coeff, bank2=x fp16 dest_low,
   bank4=14-word 常数表, bank7=-1.0, bank0/3/5/6=0)
4. 生成 `smc_N/output_bank/bank3_final.hex` = host golden (fp16 dest_low)
5. multi-stage TB 扫到只有 stage_0 → stage_count=1 → 只跑 compute
6. verify 对比 RTL bank3 dump vs host golden (per-lane ULP)

**结果 (1000 元素 / 8 SMC × 125)**:
```
SMC0..7 全 FAIL, ULP=32767 (NaN)
总点数=1000  ULP=0 的点=0 (0.0%)   最大 ULP = 32767

所有 1000 个点 RTL 输出 fp16 NaN (0x7e00), Host golden 正常
```

**RTL bank3 dump word0 样本**:
```
hex: 40807e00bf807e003f807e0000007e00
按 byte 反序 (LE lane):
  lane0 = 0x00007E00  → fp32 ≈ 1.17e-38, fp16 dest_low lane = NaN
  lane1 = 0x3F807E00  → fp32 ≈ 1.004 (fp32(1) 高 16 bit = 0x3F80), 低 16 = NaN
  lane2 = 0xBF807E00  → fp32 ≈ -1.004 (fp32(-1) 高 16 bit = 0xBF80), 低 16 = NaN
  lane3 = 0x40807E00  → fp32 ≈ 4.015 (fp32(4) 高 16 bit = 0x4080), 低 16 = NaN
```

**这就是 bug-C 的直接证据**:
- 每 lane 高 16 bit = fp32 x 的高 16 (说明 bank3 里残留 fp32 x, 没被覆写)
- 每 lane 低 16 bit = 0x7e00 (fp16 NaN, 是 Phase1.5 的 FPtoFP dest_low 写的)
- **bank3 应有 fp16 dest_low sigmoid(x), 实际 = fp32_x_high16 ⊕ fp16_NaN**

**结论**: sigmoid compute IQ 在 RTL 上完全跑出 NaN — 不是时序 / 不是数据加载错,
是 Phase1 (Exp) 或 Phase1.5 (Newton) 内部 IQ 在 RTL 上的行为 ≠ host 预期.
进一步定位 bug 请看 dbg_*.py 系列输出和 ur_w0 IQ 解码条目.
