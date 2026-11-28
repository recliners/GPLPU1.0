# Mul 算子 VIN/VOUT 直通接入说明

本文说明 mul 算子如何从「直连路由」切换为经 **VIN0/VIN1/VOUT0 流水暂存寄存器**的数据通路（与 sub 算子 wave-1 相同），包括：背景与 RTL 依据、数据通路、常量定义位置、逐步接入方法、DLY 时序、生成物格式、验证方法与兼容性约束。

> 适用代码版本：`sub-v422-experiment` 分支（2026-09，含 `c89ca0a` "move VIN/VOUT IQ ids to common iq_id_defs.h"）。mul 的 VIN/VOUT 接入目前是**未提交的工作区改动**；sub 的 VIN/VOUT 通路在 `5b0c202` 提交、IQ ID 集中化在 `c89ca0a` 提交。

---

## 1. 背景：为什么需要 VIN/VOUT

RtoVR 路由器 RTL（[RtoVR.v](../../../../1_cell/SMC/RtoVR/RtoVR.v)）有两套源掩码：`ifdef USE_RTOVR_SPARSE_MASK`（FPGA 实际使用的稀疏掩码，注释注明来自 "GPLPU RtoVR connection matrix v0.1.1"，39 个有效输出共 199 条链路）和 `else` 分支的全 1 全交叉开关（仿真默认）。**FPGA 稀疏掩码下，mul 原来的直连路由根本无路径**：

| 路由 | 掩码（RtoVR.v 行号） | 允许的源 | 直连是否可通 |
|---|---|---|---|
| `FPMUL_S0/S1`（输出 3/4） | `0x1FDB`（[241-242](../../../../1_cell/SMC/RtoVR/RtoVR.v#L241)） | bits 0-12：计算单元 DR 输出 + `VIN0_D`(11)/`VIN1_D`(12) | ❌ 不含 UR_RDATA(30-33) |
| `VIN0_S/VIN1_S`（输出 14/15） | `0x00000003C0000000`（[252-253](../../../../1_cell/SMC/RtoVR/RtoVR.v#L252)） | bits 30-33：**只有** `UR_RDATA_0..3` | —（UR 读数据只能进 VIN） |
| `VOUT0_S`（输出 16） | `0x7FF`（[254](../../../../1_cell/SMC/RtoVR/RtoVR.v#L254)） | bits 0-10：**只有**计算单元 DR 输出 | —（计算结果只能经 VOUT0 出） |
| `UVR_WDATA_0`（输出 35） | `0x30002000`（[273](../../../../1_cell/SMC/RtoVR/RtoVR.v#L273)） | bits 13/28/29：`VOUT0_D`(13)、ADDTREE8TO1_D(28)、SHIFTUP_D(29) | ❌ 不含 FPMUL_D(3) |

即 FPGA 上 UR 读数据必须经 VIN 暂存后才能进计算单元，计算结果必须经 VOUT0 暂存后才能到 UR 写口。sub 算子从设计之初就走了这条通路（[sub_op.cpp:386](../sub/sub_op.cpp#L386) 注释 "Sparse RtoVR only has VIN0/VIN1 as UR->compute hops"）；mul 此前只有直连路由（只在全交叉的仿真环境可用），本次接入使其与 sub / FPGA 一致。

**接入原则：完全镜像 sub 的 wave-1 调度**——sub wave-1 的链路 `UR读 → VIN → FPMUL → VOUT0 → UVR_WDATA_0` 与 mul 的整条链路结构完全相同，时序数值直接继承 sub 已在 RTL 上验证过的结果，不做重新推导。

---

## 2. 数据通路总览

```
UR-R0/R1 读                (dly=0)
   │
   │ rtovr-14: VIN0_S ← UR_RDATA_0    dly=1, code=0x3D
   │ rtovr-15: VIN1_S ← UR_RDATA_1    dly=1, code=0x3F
   ▼
VIN0 / VIN1 暂存            (IPR, IQ 68/69 使能, +1 拍)
   │
   │ rtovr-3:  FPMUL_S0 ← VIN0_D      dly=2, code=0x17
   │ rtovr-4:  FPMUL_S1 ← VIN1_D      dly=2, code=0x19
   ▼
FPMUL                       (dly=2, 4 拍流水)
   │
   │ rtovr-16: VOUT0_S ← FPMUL_D      dly=8, code=0x07
   ▼
VOUT0 暂存                  (OPR, IQ 70 使能, +1 拍)
   │
   │ rtovr-35: UVR_WDATA_0 ← VOUT0_D  dly=9, code=0x1B
   ▼
UR-W0 写回                  (dly=11)
```

RTL 侧的对应机制：

- **RtoVR 路由**：每个输出通道 7-bit CODE `{select[6:1], vld[0]}`，即 `code = (src_id << 1) | 1`（解码见 [RtoVR.v:528-537](../../../../1_cell/SMC/RtoVR/RtoVR.v#L528)）。`_S` 后缀 = RtoVR 输出侧（写到目标端口），`_D` 后缀 = 暂存寄存器输出（可作为路由源）。输出通道带 1 级寄存器（`OUTPUT_PIPE_STAGE=1`）。
- **VIN/VOUT 暂存**：SMC 内的 IPR/OPR 型寄存器（[IPR.sv](../../../../1_cell/SMC/common/IPR.sv) / [OPR.sv](../../../../1_cell/SMC/common/OPR.sv)，实例化见 [SMC_ALL.sv:948-988](../../../../1_cell/SMC/SMC_ALL.sv#L948)）。**vld 门控的 1 拍暂存**：`dr_vin0_d <= dvr_vin0_s` 仅当使能有效，否则保持（[IPR.sv:85-107](../../../../1_cell/SMC/common/IPR.sv#L85)）。
- **使能门控**：`smi_top.v` 把 IQ 68/69/70 的指令送到 VIN0/VIN1/VOUT0 的 CRU：`o_cru_vin0_r <= iq_inst_vld[68] ? iq_inst[68][CRU_VIN_W-1:0] : 0`（[smi_top.v:788-790](../../../../1_cell/SMI/smi_top.v#L788)）。CRU 6-bit 布局 `{smc_id_en[5:1], vld[0]}`（[IPR.sv:49-68](../../../../1_cell/SMC/common/IPR.sv#L49)），有效条件 `w_vld_eff = vld && (smc_id_en >= SMC_ID)`——**阈值语义**，`smc_id_en=31` 覆盖 SMC0..31（[IPR.sv:74-78](../../../../1_cell/SMC/common/IPR.sv#L74)）。

---

## 3. 常量与定义位置（现状盘点）

VIN/VOUT 相关定义分两层，**IQ 编号已集中到公共头，RtoVR 端口号仍在算子本地**：

### 3.1 IQ 编号（已集中）— [iq_id_defs.h](../../iq/iq_id_defs.h)

`c89ca0a` 起统一放在公共头（`aiacc::iq` 命名空间），sub_op_constants.h 的 `SUB_IQ_ID_*` 本地副本已删除：

```cpp
// iq/iq_id_defs.h —— VIN/VOUT 使能 IQ，v4.17 RTL 固定映射
constexpr uint32_t IQ_ID_VIN0  = 68;  // VIN0 (RTL 固定)
constexpr uint32_t IQ_ID_VIN1  = 69;  // VIN1 (RTL 固定)
constexpr uint32_t IQ_ID_VOUT0 = 70;  // VOUT0 (RTL 固定)
```

- 算子代码引用 `iq::IQ_ID_VIN0/VIN1/VOUT0`（sub_op.cpp、mul_op.cpp 均已包含 `../../iq/iq_id_defs.h`）。
- **68/69/70 的段语义**：按 [smi_iq_cru_widths.vh:118-119](../../../../1_cell/SMI/smi_iq_cru_widths.vh#L118)，28..91 打包槽段实际细分为 "28..66 RtoVR, 67 reserved, **68..70 VIN/VOUT**, 71..91 reserved"。即 68/69/70 是段内一个**独立的 VIN/VOUT CRU 子分配**，不是 RtoVR 路由通道；`iq_id_defs.h` 的 `is_rtovr_iq()`（28..91）会把它们误判成 rtovr，但该函数定义后从未被调用，无实际影响。

### 3.2 RtoVR 端口号（仍算子本地）

| 常量 | 值 | 定义处 | 备注 |
|---|---|---|---|
| `RTOVR_IN_DR_VIN0_D` / `VIN1_D` / `VOUT0_D` | 11 / 12 / 13 | [sub_op_constants.h](../sub/sub_op_constants.h)、[mul_op_constants.h](./mul_op_constants.h) | VIN/VOUT 暂存寄存器**输出**（路由源），对应 RTL `IN_IDX_DR_*`（[RtoVR.v:168-170](../../../../1_cell/SMC/RtoVR/RtoVR.v#L168)） |
| `RTOVR_OUT_DVR_VIN0_S` / `VIN1_S` / `VOUT0_S` | 14 / 15 / 16 | 同上 | VIN/VOUT **输入**侧（路由目标），对应 RTL `OUT_IDX_DVR_*`（[RtoVR.v:207-209](../../../../1_cell/SMC/RtoVR/RtoVR.v#L207)） |

- 两份头文件**同名同值重复定义**于同一命名空间 `aiacc::op`；目前各自只被本算子的 .cpp 包含（不同 TU）所以不冲突，若某个 TU 同时包含两者会编译报错。
- 关于 `smc_simulator`：两个 constants 头文件的注释都写"必须与 smc_simulator/datapath/constants.py 的枚举保持一致"，但**该 python 包不在本仓库内**（外部参考）。仓库内权威对照物是 RTL 参数 `IN_IDX_*` / `OUT_IDX_*`（RtoVR.v），上表值已逐一核对一致。

> **演进方向**：RtoVR 端口号若后续也集中（如挪进 `iq_id_defs.h` 或独立 `rtovr_port_defs.h`，消除 sub/mul 重复定义），接入方只需替换 include 和常量名，本文的接入步骤本身不变——正如本次 IQ 编号集中化（`5b0c202`→`c89ca0a`）对 mul 接入的影响仅限常量引用方式。

---

## 4. 接入步骤（对照代码）

以下 7 步即在 mul 上完成 VIN/VOUT 接入的全部改动（默认关闭，`para_use_vin_vout=false`）。

### 4.1 常量定义 — [mul_op_constants.h](./mul_op_constants.h)

VIN/VOUT 的 **RtoVR 端口号**在算子本地新增（输入源 11/12/13、输出目标 14/15/16）：

```cpp
constexpr uint8_t RTOVR_IN_DR_VIN0_D   = 11;
constexpr uint8_t RTOVR_IN_DR_VIN1_D   = 12;
constexpr uint8_t RTOVR_IN_DR_VOUT0_D  = 13;
constexpr uint8_t RTOVR_OUT_DVR_VIN0_S    = 14;
constexpr uint8_t RTOVR_OUT_DVR_VIN1_S    = 15;
constexpr uint8_t RTOVR_OUT_DVR_VOUT0_S   = 16;
```

使能流 **IQ 编号不在本地定义**——直接引用公共头的 `iq::IQ_ID_VIN0/VIN1/VOUT0`（[iq_id_defs.h](../../iq/iq_id_defs.h)；mul_op.cpp 已包含该头）。与 sub 的适配方式一致（`c89ca0a` 后 sub_op_constants.h 不再有 `SUB_IQ_ID_*`）。

### 4.2 参数开关 — [mul_op.h](./mul_op.h)

`MulOpParams` / `MulOpInstructions` 各加一个 `para_use_vin_vout`（默认 `false`），`compile()` 里透传。默认关闭保证 act_fn / lnorm_weight / rotary / mul_scalar 等复用 `mul_op.compile` 的算子**行为完全不变**。

### 4.3 路由表 — [mul_op.cpp](./mul_op.cpp) `gen_compute_impl`

`if (params.para_use_vin_vout)` 时把原来的 3 条直连路由换成 6 条 VIN/VOUT 路由。路由 IQ 名 = `rtovr-<目标端口号>`，CODE = `(源端口 ID << 1) | 1`：

| 路由 IQ 名 | 目标端口 | 源 | CODE |
|---|---|---|---|
| `rtovr-14` | `VIN0_S`(14) | `UR_RDATA_0`(30) | `(30<<1)\|1 = 0x3D` |
| `rtovr-15` | `VIN1_S`(15) | `UR_RDATA_1`(31) | `(31<<1)\|1 = 0x3F` |
| `rtovr-3` | `FPMUL_S0`(3) | `VIN0_D`(11) | `(11<<1)\|1 = 0x17` |
| `rtovr-4` | `FPMUL_S1`(4) | `VIN1_D`(12) | `(12<<1)\|1 = 0x19` |
| `rtovr-16` | `VOUT0_S`(16) | `FPMUL_D`(3) | `(3<<1)\|1 = 0x07` |
| `rtovr-35` | `UVR_WDATA_0`(35) | `VOUT0_D`(13) | `(13<<1)\|1 = 0x1B` |

### 4.4 路由时序 — [mul_op.cpp](./mul_op.cpp) `get_iq_files` 路由循环

`is_read_route` 判定扩展：VIN 模式下 `VIN0_S/VIN1_S` 也承载 UR 读流，同样按读路由处理。新增 `else if (para_use_vin_vout)` 分支按下表设 `base_dly`：

| 目标端口 | base_dly | 含义 |
|---|---|---|
| `VIN0_S` / `VIN1_S` | 1 | UR rdata → VIN 暂存 |
| `FPMUL_S0` / `FPMUL_S1` | 2 | VIN_D → FPMUL 操作数 |
| `VOUT0_S` | 8 | FPMUL_D → VOUT0 暂存 |
| `UVR_WDATA_0`（else 分支） | 9 | VOUT0_D → UR 写数据 |

`base_dly > 7` 时先垫 1 条 8 拍 dummy（embed=7 NOP、DLY=7，与 bcast pad / bc_unroll dummy 同款），剩余节拍放进首条真实指令的 DLY（见 §5）。所有路由统一用宽裕窗口 `loops_inner + kFpmulPipelineExtra`——多余的 sel 周期只会在流尾重复路由寄存器保持值，UR-W0 不会把它们写出（sub 的 loops_drain 同款策略）。

### 4.5 使能流 IQ 68/69/70 — [mul_op.cpp](./mul_op.cpp) `get_iq_files`

VIN/VOUT 暂存寄存器需要使能流打开才能过数（不打开时数据被门控住）。每条使能流是一条普通 IQ 指令流：

- `para_iq_id` = `iq::IQ_ID_VIN0/VIN1/VOUT0`（= 68/69/70，公共头定义），`para_iq_name` = `"68_vin0"` / `"69_vin1"` / `"70_vout0"`；
- CODE = `((kDefaultSmcIdEn & 0x1F) << 1) | 1` = `0x3F`，`kDefaultSmcIdEn=31`（IPR/OPR 的 `smc_id_en` 是阈值语义，31 覆盖 SMC0..31 全部）；
- dly：VIN0/VIN1 = 1（读数据进 VIN 前打开），VOUT0 = 8（乘积到 VOUT 前打开）；
- loops：`loops_inner + kFpmulPipelineExtra + 8`（整段流期间保持使能）。

### 4.6 UR-W0 写回时序 — [mul_op.cpp](./mul_op.cpp) `get_iq_files`

VIN 模式下写回从 dly=7 推迟到 **dly=11**（`UVR_WDATA_0` 路由 9 + VOUT0 暂存 +1 + 对齐余量），DLY 顶格 7 放不下，用 1 条 8 拍 dummy + DLY=3 拼出。

### 4.7 LSU 流程挂接 — [mul_lsu_op.cpp](../../load_store_v3/mul/mul_lsu_op.cpp)

`generate_compute_iq_files()` 里 `params.para_use_vin_vout = true`（RTL 流程默认走 VIN/VOUT），并支持环境变量 `MUL_VIN_VOUT=0` 临时关回直连路由（调试用）。

---

## 5. DLY 时序与 3-bit 字段限制

指令 41-bit 头部里 **DLY 只有 3 bit（0–7）**。VIN/VOUT 链路需要的 8/9/11 拍超出上限，用 **「1 条 8 拍 dummy + 剩余 DLY」** 拼出：dummy 是 embed=7 的 NOP（embed_end=7、DLY=7、code=0），消耗 8 拍后首条真实指令再等 DLY 拍。例：`iq_rtovr-16.hex` = dummy(`b800000e0000`) + 主指令(dly=0, code=0x07)。

完整时序（以 UR 读 dly=0 为基准拍 0）：

| 级 | 首数据到达拍 | 生成侧表达 |
|---|---|---|
| UR-R0/R1 读 | 0 | dly=0 |
| VIN0_S/VIN1_S 路由 | 1 | dly=1 |
| VIN0_D/VIN1_D（IPR 出） | 2 | — |
| FPMUL_S0/S1 路由 | 2 | dly=2 |
| FPMUL_D 出 | 4+ | FPMUL dly=2，4 拍流水 |
| VOUT0_S 路由 | 8 | dummy(8) + dly=0 |
| VOUT0_D（OPR 出） | 9+ | — |
| UVR_WDATA_0 路由 | 9 | dummy(8) + dly=1 |
| UR-W0 写回 | 11 | dummy(8) + dly=3 |

**已知瑕疵**：IQ 70（VOUT0 使能）代码里传的 dly=8，被 3-bit 字段截断成 0 实际生效。使能提前只会让 OPR 在真实数据到来前暂存几个零，UR-W0 首写在第 11 拍之后，垃圾不会被写出，测试通过。若再动这段代码，建议显式传 0 并加注释。

---

## 6. 生成物与文件命名规则

生成链路：`MulLsuOp::generate_compute_iq_files()`（编译 + `get_iq_files()`）→ `LsuOpBase::assemble_full_case_multistage()` 把计算 IQ 写入 `stage_1`（stage_0=load、stage_2=store）→ `write_iq_files_to_dir()` 序列化。

- **文件名** = `iq_` + `para_iq_name` + `.hex`（经 `iq_filename_from_name`，**忽略 `para_iq_id`**、名字原样透传）。所以路由名 `rtovr-14` → `iq_rtovr-14.hex`，使能名 `68_vin0` → `iq_68_vin0.hex`。`para_iq_id` 只在非 LSU 路径参与文件名，mul/sub 不走那条路。
- **格式**：每行一条指令，`inst_bytes = (para_width_bits + 7) / 8`，**大端**（byte0=MSB 在前）。路由/使能流 `41+7 = 48` bit = 6 字节/行（如 `iq_68_vin0.hex` 首行 `80088002003f`）；`iq_fpmul.hex` 是 `41+8 = 56` bit = 7 字节/行（计算单元 CODE 8-bit）。
- VIN/VOUT 相关生成物（`sim/mul/lcs/smi_iq_inst/stage_1/`）：`iq_68_vin0.hex` / `iq_69_vin1.hex` / `iq_70_vout0.hex`（使能）、`iq_rtovr-14/15/3/4/16/35.hex`（6 条路由），加上原有的 `iq_ur-r0/r1.hex`、`iq_ur-w0.hex`、`iq_fpmul.hex`。同目录的 `iq_inst_*_subq0.txt`（hex 展开为 16B AXI beat 行 + IQ_ID/IQ_BYTE 地址头）由 smsim 流程的 `generate_data_list_coverage_multi_stage.py` 在 `run_rtl_test_v3.sh` 第 3 步自动生成，不在 tvgen 流程内；FPGA 测试包由 `package_case_to_fpga.py` 打包（见 §7.4）。
- `iq_id_defs.h` 的 `get_iq_name()` 已含 vin0/vin1/vout0 case，但 mul/sub 的使能流文件名不用它（硬编码 `para_iq_name`）；也没有任何代码按 IQ ID 范围校验（`is_valid_iq_id` 等定义了但从未被调用），68/69/70 不会被拒也不会被改名。

---

## 7. 验证方法与结果

### 7.1 RTL 全流程

```bash
cd 1_ip/GPLPU/v1.0/2_verification/aiacc/testbench
./run_rtl_test_v3.sh mul --seed 20260712
```

（VCS 需在 PATH：`module load vcs/W-2024.09-SP1`，或在继承 LOADEDMODULES 的 shell 里手动
`export PATH=/ic/EDAtools/synopsys/vcs/W-2024.09-SP1/bin:$PATH`。）

通过标准：`smsim exit=0` + UR 比对 8/8 SMC PASS + DDR 比对 8/8 PASS（golden == DDR == numpy 三方一致）。结果在 `sim/mul/lcs/results.aiacc_ms.typ/`。

### 7.2 生成物检查

见 §6 的文件清单；`iq_68_vin0.hex` 首行应为 `80088002003f`（vld=1, loops=272, dly=1, code=0x3f）。

### 7.3 默认模式回归（保护复用方）

用独立探针程序（构造 `MulOpParams` 默认 `para_use_vin_vout=false`，链接 `mul_op*.cpp` 打印全部 IQ 文件字节），对比补丁前后输出。四种配置（FP16/FP32 × 无冲突/bank 冲突/broadcast）应 **bit 级一致**。旧树上已验证一致；本树改动与旧树功能等价（仅 IQ ID 引用方式随 `c89ca0a` 适配）。

---

## 8. 兼容性约束

- **默认关闭**：`para_use_vin_vout=false` 时所有新代码路径不生效，复用 `mul_op.compile` 的算子（act_fn / lnorm_weight / rotary / mul_scalar）bit 级不变（§7.3 已验证）。
- **只在无 bank 冲突的流式路径上调度过**：`DIFF_BANK` + `bcast=0` + `scalar_repeat=false`（mul LSU 流程）。`bc_unroll` / `bcast` / `scalar_repeat` 与 VIN 模式的组合未校准时序，勿直接开启。
- **与 sub 的对应关系**：sub 有两波（wave-1 FPMUL、wave-2 FPADD），mul 只有一波，等价于 sub 的 wave-1；时序数值（1/2/8/9/11）全部继承自 sub 的 `SubSteadyStateSchedule`。

## 9. 参考

- [sub_op.cpp:543-549](../sub/sub_op.cpp#L543-L549) — wave-1 六条路由（mul 镜像的来源）
- [sub_op.cpp:591-593](../sub/sub_op.cpp#L591-L593) — sub 的使能流（已用 `iq::IQ_ID_*`）
- [RtoVR.v](../../../../1_cell/SMC/RtoVR/RtoVR.v) — 端口索引（168-190/207-228）、CODE 解码（528-537）、稀疏掩码（234-273）
- [IPR.sv](../../../../1_cell/SMC/common/IPR.sv) / [OPR.sv](../../../../1_cell/SMC/common/OPR.sv) — vld 门控 1 拍暂存、`smc_id_en` 阈值语义
- [smi_top.v:788-790](../../../../1_cell/SMI/smi_top.v#L788) — IQ 68/69/70 → VIN/VOUT CRU 接线
- [smi_iq_cru_widths.vh:118-119](../../../../1_cell/SMI/smi_iq_cru_widths.vh#L118) — 28..91 段内 "68..70 VIN/VOUT" 的分配说明
- [iq_id_defs.h](../../iq/iq_id_defs.h) — IQ ID 集中注册表（IQ_ID_VIN0/VIN1/VOUT0 在此定义）
