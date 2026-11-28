# Mul 算子技术报告

**功能公式**: `out[i] = input[i] × other[i]`

**支持数据类型**：FP32×4（4路并行）、FP16×8（8路并行）

---

## 一、系统架构总览

### 1.1 数据通路

Mul 算子是纯乘法算子，只需要 1 个计算单元（FPMUL）：

```
┌───────────┐   ┌───────────┐
│  UR-R0    │   │  UR-R1    │
│  (input)  │   │  (other)  │
└─────┬─────┘   └─────┬─────┘
      │               │
┌─────┴─────┐   ┌─────┴─────┐
│ RtoVR In  │   │ RtoVR In  │
│ port3→S0  │   │ port4→S1  │
│ (src=30)  │   │ (src=31)  │
└─────┬─────┘   └─────┴─────┘
      │               │
   ┌──┴───────────────┘
   │
┌──┴──────┐
│  FPMUL  │  latency = 4
│ input × │
│  other  │
└──┬──────┘
   │
┌──┴───────┐
│ RtoVR Out│
│ port35   │
│ (src=3)  │
└──┬───────┘
   │
┌──┴──────┐
│ UR-W0   │
│ (output)│
└─────────┘
```

### 1.2 RtoVR 路由映射

| 阶段 | RtoVR IQ 名 | 目标端口 | 数据来源 | CODE 值 |
|:-----|:------------|:---------|:---------|:--------|
| 输入路由 | `rtovr-3` | FPMUL_S0 | UR_RDATA_0 (src=30) | `0x3D` |
| 输入路由 | `rtovr-4` | FPMUL_S1 | UR_RDATA_1 (src=31) | `0x3F` |
| 输出路由 | `rtovr-35` | UVR_WDATA_0 | DR_FPMUL_D (src=3) | `0x07` |

### 1.3 源文件结构

| 文件 | 功能 |
|:-----|:-----|
| `mul_op.cpp` | 主入口：compile + get_iq_files + golden + tvgen |
| `mul_op.h` | 数据结构定义：MulOpParams, MulOpInstructions, MulOp |
| `mul_op_bank_conflict.cpp / .h` | 图着色法 Bank 冲突检测与 Slot 分配 |
| `mul_op_ur_inst.cpp / .h` | UR 读写微指令 CRU 生成 |
| `mul_op_rtovr_inst.cpp / .h` | RtoVR 路由微指令生成 |
| `mul_op_compute_inst.cpp / .h` | FPMUL 计算微指令 CRU 生成 |
| `mul_op_constants.h` | RtoVR 端口编号常量定义 |
| `ur_code_extractor.h` | UR CODE 字段解析工具 |

---

## 二、TVGen — 测试向量生成

### 2.1 随机数据生成

`fill_random_request()` 生成测试数据：

```cpp
// input_tensor: N×C×H×W 个随机 float
// other_tensor: N×C×H×W 个随机 float (同维度)
```

输入和其他操作数的维度必须完全一致。

### 2.2 UR 存储布局

`compile(req)` 根据 `layout_mode` 决定布局：

**默认分离模式（DIFF_BANK）**：每个 tensor 放不同 bank
```
input  → bank0, addr=0
other  → bank1, addr=0
output → bank2, addr=0    → 无冲突
```

**Bank Conflict 模式**：按请求参数分配 bank，可能出现冲突
```
input  → bank[ib], addr=ia
other  → bank[ob], addr=oa     → 可能多个 tensor 在同一 bank
output → bank[xb], addr=xa
```

具体冲突类型：

| 场景 | 条件 | 冲突端口 |
|:-----|:-----|:---------|
| 无冲突 | ib≠ob≠xb | R0, R1, W0 全独立 |
| 输入-输入冲突 | ib==ob | R0 和 R1 竞争同 bank |
| 输入-输出冲突 | ib==xb | R0 和 W0 竞争同 bank |
| 其他-输出冲突 | ob==xb | R1 和 W0 竞争同 bank |
| 全冲突 | ib==ob==xb | 三端口全部竞争 |

### 2.3 Golden 计算

`calculate_golden()` 逐元素计算参考值：

```cpp
// FP32:
//   out = input[i] * other[i]
//   直接 float 乘法，序列化为 4 字节小端序

// FP16:
//   a16 = float32_to_float16(input[i])   // 截断到 FP16 精度
//   b16 = float32_to_float16(other[i])   // 截断到 FP16 精度
//   a_truncated = float16_to_float32(a16) // 还原为 FP32
//   b_truncated = float16_to_float32(b16) // 还原为 FP32
//   out = float32_to_float16(a_truncated * b_truncated)
```

> **关键点**：FP16 模式下，golden 必须先将操作数 roundtrip 截断到 FP16 精度后再做乘法。这是因为仿真器收到的实际操作数是经过 `generate_data()` 的 FP32→FP16 序列化后的值，精度已经损失。如果不做 roundtrip 截断，golden 会使用更高精度的 FP32 操作数，导致结果与仿真器不匹配。

### 2.4 二进制数据序列化

`generate_data()` 将 float→binary，写入 UR 初始化文件：

| 类型 | 每元素字节数 | 每 word 元素数 | 格式 |
|:-----|:------------|:--------------|:-----|
| FP32 | 4 bytes | 4 (128bit/32bit) | 小端序 |
| FP16 | 2 bytes | 8 (128bit/16bit) | 小端序 |

---

## 三、指令架构

### 3.1 IQ 指令格式（41-bit 头部 + 可变长 CODE）

```
MSB                                                              LSB
┌────┬────┬───────┬──────────┬────────┬──────┬─────┬─────┬───────────┐
│VLD │JUMP│EMBED  │EMBED_END │ LOOPS  │ COND │ DLY │ INC │INC_EMBED  │ CODE...
│ 1b │ 1b │ 3b    │  6b      │  10b   │  7b  │ 3b  │ 4b  │   6b      │ N bits
└────┴────┴───────┴──────────┴────────┴──────┴─────┴─────┴───────────┘
```

| 字段 | 位宽 | 说明 |
|:-----|:-----|:-----|
| **VLD** | 1 | 指令有效位。0=NOP |
| **JUMP** | 1 | 跳转标志（end 指令） |
| **EMBED** | 3 | >0 标记嵌套循环外层头 |
| **EMBED_END** | 6 | >0 标记嵌套循环内层尾 |
| **LOOPS** | 10 | 循环次数（实际执行 LOOPS+1 次），最大 1023 |
| **COND** | 7 | 条件执行（Mul 未使用） |
| **DLY** | 3 | 启动延迟（0~7 周期），超过 7 需 dummy 指令 |
| **INC** | 4 | 地址增量（有符号），每次循环后 addr += INC |
| **INC_EMBED** | 6 | EMBED 外层地址增量 |

### 3.2 各 IQ 的 CODE 字段

| IQ | CODE 位宽 | 指令总宽 | 内容 |
|:---|:----------|:---------|:-----|
| UR-R0 (input) | 12 bits | 53b | bank(3b) + addr(9b) + RE |
| UR-R1 (other) | 12 bits | 53b | bank(3b) + addr(9b) + RE |
| UR-W0 (output) | 28 bits | 69b | bank(3b) + addr(9b) + WE + WBE(16b) |
| FPMUL | 3 bits | 44b | valid + src_prec + dst_prec |
| RtoVR (per-port) | 7 bits | 48b | valid(1b) + select(6b) |

### 3.3 FPMUL 指令编码

```
┌──────┬──────────┬──────────┐
│ VLD  │ SRC_PREC │ DST_PREC │
│ 1bit │   1bit   │   1bit   │
└──────┴──────────┴──────────┘
```

| 数据类型 | VLD | SRC_PREC | DST_PREC | 含义 |
|:---------|:----|:---------|:---------|:-----|
| FP32 | 1 | 1 | 1 | 32-bit 精度输入输出 |
| FP16 | 1 | 0 | 0 | 16-bit 精度输入输出 |

FP16 模式下，FPMUL 自动切换为 8 路 SIMD（每个 128-bit word 包含 8 个 FP16 元素），每个 lane 独立完成：FP16→FP32→乘法→FP32→FP16 的转换流水线。

### 3.4 IQ 状态机

```
          ┌────────────┐
          │   IDLE     │ ← PC < len(memory) 时 fetch
          │  (FETCH)   │
          └──┬───┬─────┘
    DLY>0    │   │  DLY=0
             ▼   ▼
     ┌───────────┐  ┌───────────────┐
     │  DELAY    │  │   EXECUTE     │
     │  ACTIVE   │  │ (LOOP ACTIVE) │
     │ countdown │  │   repeat      │
     └───────────┘  └───────────────┘
```

- **DLY**：首次 fetch 时等待 DLY 周期。EMBED 外层 re-fetch 时**跳过 DLY**
- **LOOPS**：指令执行 LOOPS+1 次，每次应用 INC
- **EMBED**：外层执行 N+1 次，每轮内层执行 M+1 次

---

## 四、编译流程 — compile()

### 步骤 1：参数解析

```cpp
MulOpParams params;
params.para_n = req.dimensions.n;
params.para_c = req.dimensions.c;
params.para_h = req.dimensions.h;
params.para_w = req.dimensions.w;
params.para_dtype = (dtype == "fp16") ? MulDataType::FP16 : MulDataType::FP32;
```

### 步骤 2：Bank 冲突检测与 Slot 分配

```cpp
result.para_num_slots = compute_slot_allocation(params, slot_accesses, port_slots);
// port_slots[0] = R0(input) 的 slot
// port_slots[1] = R1(other) 的 slot
// port_slots[2] = W0(output) 的 slot
```

### 步骤 3：计算循环参数

```cpp
total_elems = N × C × H × W
elems_per_word = (dtype == FP32) ? 4 : 8    // 128-bit word 的元素密度
total_steps = ⌈total_elems / elems_per_word⌉
```

### 步骤 4：生成 UR 读写指令

```cpp
gen_ur_insts_impl(params, result);
// → gen_ur_read_inst():  设置 R0(input), R1(other) 的 bank + addr + RE
// → gen_ur_write_inst(): 设置 W0(output) 的 bank + addr + WE + WBE
```

### 步骤 5：生成路由和计算指令

```cpp
gen_compute_impl(params, result);
// → rtovr-3:  UR_RDATA_0 → FPMUL_S0  (input路由)
// → rtovr-4:  UR_RDATA_1 → FPMUL_S1  (other路由)
// → rtovr-35: DR_FPMUL_D → UVR_WDATA_0 (输出路由)
// → gen_fpmul_inst(): valid=1, precision=FP32/FP16
```

---

## 五、Bank 冲突解决

### 5.1 冲突检测 — 图着色法

使用通用图着色算法：

```
端口：R0(input), R1(other), W0(output)
问题：同一 bank 的端口必须在不同时间槽执行

算法：
1. 统计每个 bank 被哪些端口访问
2. 构建冲突图（邻接矩阵：共享 bank 的端口之间连边）
3. 贪心着色：按端口顺序分配最小可用 slot
4. num_slots = max(slot) + 1
```

### 5.2 冲突着色示例

**示例 1：无冲突（3 端口 3 不同 bank）**
```
R0→bank0, R1→bank1, W0→bank2
冲突图：无边
port_slots = [0, 0, 0]
num_slots = 1    → 全流水线
```

**示例 2：输入-输入冲突（R0, R1 同 bank）**
```
R0→bank0, R1→bank0, W0→bank1
冲突图：R0—R1
port_slots = [0, 1, 0]
num_slots = 2    → R0 和 R1 交替执行
```

**示例 3：全冲突（3 端口同 bank）**
```
R0→bank0, R1→bank0, W0→bank0
冲突图：R0—R1, R0—W0, R1—W0 (完全图)
port_slots = [0, 1, 2]
num_slots = 3    → 完全串行
```

### 5.3 DLY 对齐 — align_dly_to_slot()

```cpp
// 返回 >= base_dly 的最小值，使得 result % num_slots == target_slot
uint32_t align_dly_to_slot(base_dly, target_slot, num_slots)
```

确保每个端口在正确的时间槽首次执行。

### 5.4 EMBED 指令生成（冲突模式）

当 `num_slots > 1` 时，每个 IQ 使用 EMBED 嵌套循环：

```
outer: EMBED=1, LOOPS=N-1,    DLY=aligned, INC=1, CODE=实际操作
inner: EMBED_END=1, LOOPS=s-1, DLY=0,       INC=0, CODE=0 (NOP)
```

其中 `s = num_slots - 1`（内层 NOP 用于填充时间槽间隔）。

**Period = 1(执行) + s(NOP) = num_slots**

---

## 六、流水线时序

### 6.1 无冲突模式（num_slots=1）

每个 IQ 用简单 **LOOPS** 循环，全流水线执行：

```
Cycle:  0   1   2   3   4   5   6   7   8   9  ...
R0:    [i0] [i1] [i2] [i3] ...                      DLY=0, LOOPS=N-1, INC=1
R1:    [o0] [o1] [o2] [o3] ...                      DLY=0, LOOPS=N-1, INC=1
rtovr-3/4: ─── 已预配置路由 ────
FPMUL:      [m0] [m1] [m2] [m3] ...                 DLY=1
                              ↓ latency=4
rtovr-35:  ─── 已预配置路由 ────
W0:                       [w0] [w1] [w2] ...         DLY=5

                     ┌──────────────────────┐
                     │  FPMUL Pipeline (4级)  │
             i0,o0 →│ S1 → S2 → S3 → S4    │→ result0
             i1,o1 →│ S1 → S2 → S3 → S4    │→ result1
             ...    │ ...                    │→ ...
                     └──────────────────────┘
```

**吞吐**：稳态 **1 word/cycle**

**总周期数**：约 N + 5（N = total_steps，5 = pipeline startup 延迟）

**典型示例**：672 elements / 4 per word = 168 words → 约 173 cycles (FP32)

### 6.2 2-way 冲突模式（num_slots=2）

R0 和 R1 竞争同 bank，通过 EMBED 循环交替执行：

```
Cycle:  0   1   2   3   4   5   6   7   8   9  10  11  ...
R0:    [i0]  ·  [i1]  ·  [i2]  ·  ...                    slot=0, 每2周期1次
R1:     ·  [o0]  ·  [o1]  ·  [o2] ...                    slot=1, 每2周期1次
FPMUL:       ·  [m0]  ·  [m1]  ·  [m2] ...
W0:                          ·  [w0]  ·  [w1] ...
```

**吞吐**：稳态 **1 word/2 cycles**

**总周期数**：约 2N + 5

### 6.3 3-way 冲突模式（num_slots=3）

三端口全部竞争同 bank，完全串行：

```
Cycle:  0   1   2   3   4   5   6   7   8   ...
R0:    [i0]  ·   ·  [i1]  ·   ·  [i2] ...        slot=0, 每3周期1次
R1:     ·  [o0]  ·   ·  [o1]  ·   ·   ...        slot=1, 每3周期1次
W0:     ·   ·  [w?] ...                           slot=2, 每3周期1次
FPMUL:           ·  [m0]  ·   ·  [m1] ...
```

**吞吐**：稳态 **1 word/3 cycles**

**总周期数**：约 3N + 5

### 6.4 时序对比总结

| 场景 | num_slots | 吞吐率 | 168 words 估计周期 |
|:-----|:----------|:-------|:-------------------|
| 无冲突 | 1 | 1 word/cycle | ~173 |
| 2-way 冲突 | 2 | 1 word/2 cycles | ~341 |
| 3-way 冲突 | 3 | 1 word/3 cycles | ~509 |

---

## 七、FP16 模式详解

### 7.1 FPMUL 的 FP16 SIMD 模式

当 `src_prec=0, dst_prec=0` 时，FPMUL 自动切换到 8×FP16 SIMD 模式：

```
128-bit input word:
┌───────┬───────┬───────┬───────┬───────┬───────┬───────┬───────┐
│ FP16  │ FP16  │ FP16  │ FP16  │ FP16  │ FP16  │ FP16  │ FP16  │
│ [0]   │ [1]   │ [2]   │ [3]   │ [4]   │ [5]   │ [6]   │ [7]   │
└───┬───┴───┬───┴───┬───┴───┬───┴───┬───┴───┬───┴───┬───┴───┬───┘
    ↓       ↓       ↓       ↓       ↓       ↓       ↓       ↓
  ┌─┴─┐  ┌─┴─┐  ┌─┴─┐  ┌─┴─┐  ┌─┴─┐  ┌─┴─┐  ┌─┴─┐  ┌─┴─┐
  │×  │  │×  │  │×  │  │×  │  │×  │  │×  │  │×  │  │×  │  8 parallel
  └─┬─┘  └─┬─┘  └─┬─┘  └─┬─┘  └─┬─┘  └─┬─┘  └─┬─┘  └─┬─┘  multipliers
    ↓       ↓       ↓       ↓       ↓       ↓       ↓       ↓
┌───┴───┬───┴───┬───┴───┬───┴───┬───┴───┬───┴───┬───┴───┬───┴───┐
│ FP16  │ FP16  │ FP16  │ FP16  │ FP16  │ FP16  │ FP16  │ FP16  │
│ out[0]│ out[1]│ out[2]│ out[3]│ out[4]│ out[5]│ out[6]│ out[7]│
└───────┴───────┴───────┴───────┴───────┴───────┴───────┴───────┘
```

每个 lane 的计算过程：`FP16 → 提升为 FP32 → 乘法 → 截断为 FP16`

### 7.2 FP16 Golden 精度一致性

仿真器中的乘法流程：
```python
# fp_mul_unit.py 的 FP16 evaluate
for lane in range(8):
    f0 = struct.unpack('<e', fp16_bytes_0[lane])[0]  # FP16 → float
    f1 = struct.unpack('<e', fp16_bytes_1[lane])[0]  # FP16 → float
    result = f0 * f1                                  # float 乘法
    result_fp16 = struct.pack('<e', result)            # float → FP16
```

Golden 的匹配方案：
```cpp
// calculate_golden() 中的 FP16 分支
uint16_t a16 = float32_to_float16(input_f32[i]);     // 截断操作数
uint16_t b16 = float32_to_float16(other_f32[i]);     // 截断操作数
float a = float16_to_float32(a16);                    // 还原
float b = float16_to_float32(b16);                    // 还原
float out = a * b;                                     // 与仿真器相同精度
uint16_t result = float32_to_float16(out);             // 截断结果
```

---

## 八、仿真器执行

### 8.1 smc_core.py step() 执行顺序

每个周期：

```
1. IQ evaluate       → 获取当前指令 (read/write/compute controls)
2. RtoVR IQ evaluate → 获取路由配置更新
3. 读当前状态        → get_read_data() 获取 UR bank 数据
                       get_outputs() 获取计算单元上一周期结果
4. RtoVR evaluate    → 根据路由矩阵分发数据
5. 计算单元 evaluate  → FPMUL 根据输入执行乘法
6. UR evaluate       → 写入输出 bank
7. tick()            → 时钟沿，更新流水线寄存器
```

> **关键**：`get_outputs()` 返回 tick 前的 dr_d（上一周期的结果），`evaluate` 设置 _next 状态，`tick` 才真正更新。

### 8.2 FPMUL 流水线

`fp_mul_unit.py` 实现 4 级流水线：

```
Stage 1: 接收输入 (input, other)
Stage 2: 乘法计算
Stage 3: 结果对齐
Stage 4: 输出 (dr_d 寄存器)
```

每个周期 tick 时，pipeline 向前推进：`pipeline[i] = pipeline[i-1]`

---

## 九、验证体系

### 9.1 测试流程总览

```
                      ┌──────────┐
   mul_op.cpp ──────→ │  TVGen   │──→ IQ hex files
   (compile)          │          │──→ UR init data (input.bin, other.bin)
                      │          │──→ Golden data (golden.bin)
                      └──────────┘
                           │
                           ▼
                      ┌──────────────┐
   smc_simulator ───→ │  run_sim.py  │──→ 逐周期仿真执行
   (独立 Python)      │              │──→ 读 UR output bank
                      └──────────────┘
                           │
                           ▼
                      ┌──────────┐
                      │ Compare  │──→ output vs golden
                      │          │──→ mismatch count → PASS/FAIL
                      └──────────┘
```

### 9.2 三层验证策略

| 层级 | 方法 | 覆盖范围 | 命令 |
|:-----|:-----|:---------|:-----|
| **单元测试** | `make mul` + `make sim` | 单个 seed + 单个配置 | `make mul mode-fp32 seed-1 && make sim` |
| **回归测试** | `run_all_ops_test.sh` | 4 配置 × N seeds | `bash scripts/run_all_ops_test.sh 20` |
| **E2E 场景测试** | `run_e2e_mul.sh` | 5 种冲突场景 × 2 dtype | `bash e2e_mul_v4/run_e2e_mul.sh` |

### 9.3 覆盖矩阵

| 维度 | 覆盖值 |
|:-----|:-------|
| 数据类型 | FP32, FP16 |
| Bank 模式 | 无冲突, 输入-输入冲突, 输入-输出冲突, 其他-输出冲突, 全冲突 |
| 张量维度 | 随机 N×C×H×W (通过不同 seed 覆盖小/中/大张量) |
| 数据范围 | [-10.0, 10.0] 随机浮点数 |

### 9.4 最近一次验证结果

**回归测试（4 配置 × 5 seeds = 20 用例）**

```
mul:fp32      seed 1~5: 全部 PASS
mul:fp16      seed 1~5: 全部 PASS
mul:fp32:bc   seed 1~5: 全部 PASS
mul:fp16:bc   seed 1~5: 全部 PASS

总计: 20/20 全部通过 ✅
```

**E2E 场景测试（5 冲突场景 × 2 dtype = 10 用例）**

```
e2e_mul_no_conflict             PASS (672/672)
e2e_mul_input_output_conflict   PASS (672/672)
e2e_mul_input_other_conflict    PASS (672/672)
e2e_mul_other_output_conflict   PASS (672/672)
e2e_mul_all_conflict            PASS (672/672)
e2e_mul_no_conflict_fp16        PASS (672/672)
e2e_mul_input_output_conflict_fp16   PASS (672/672)
e2e_mul_input_other_conflict_fp16    PASS (672/672)
e2e_mul_other_output_conflict_fp16   PASS (672/672)
e2e_mul_all_conflict_fp16            PASS (672/672)

总计: 10/10 全部通过 ✅
```

---

## 十、已知问题与修复记录

### 10.1 FP16 Golden 精度不匹配（已修复）

**问题**：`calculate_golden()` 直接用 FP32 精度的原始操作数做乘法后截断为 FP16，但仿真器实际操作的是经过 FP16 截断后的操作数。

**表现**：FP16 模式下 262/768 个结果 mismatch。

**修复**：在 golden 计算中先对操作数做 FP32→FP16→FP32 roundtrip 截断再相乘。

### 10.2 simulator_config.json 重复 ur_init（已修复）

**问题**：`simulator_config_gen.cpp` 中有冗余的 JSON 生成块，导致 `JSONDecodeError`。

**修复**：删除冗余块，保留单一入口。

### 10.3 tvgen 算子名传递（已修复）

**问题**：`write_simulator_config()` 未正确传递算子名，导致仿真器配置崩溃。

**修复**：新增 `op_name` 参数并在调用处显式传入。
