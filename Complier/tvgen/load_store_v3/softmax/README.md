# Softmax LSU (load_store_v3)

softmax dim=-1、每 SMC 一整行、fp16 进出的真 L-C-S 用例，两种模式：

- **legacy（W≤128）**：fp16 dest_low 进出，11 stage；微码 = `op/softmax` 已单-SMC gate 验证的 5 相
  + 本目录新写的 fp16 upcast/清零+downcast 两小相；按 phase↔stage 1:1 拆成独立触发
  （归约屏障所致；TB 自动遍历任意数量 stage，lnorm multitile 240 stage 先例）。
- **streaming（W>128）**：dense 8×fp16/word 打包常驻 bank7，按 128-elem 子段三遍流水
  （Pass1 max / Pass2 sub+e+S / Pass3 norm+y），bank7 原位覆写（Load x dense → Pass2 回写 x′
  → Pass3 回写 y → Store）。W=1147 → padded 1152 = 144 dense words = 9 子段 → 104 stage。

## stage 映射（legacy，共 11 个）

| stage | tag | 内容 |
|---|---|---|
| 0 | load | LDBAXI：bank1=coeff(5w) / bank2=x(fp16 destlow, words) / bank4=const(20w) |
| 1 | upcast | FPtoFP fp16→fp32，bank2 in-place（sigmoid Phase0 同构，无 ×(-1)） |
| 2 | init_max_acc | bank4@19(-Inf) → bank6@0（列 max 锦标赛初值，4 lane 全 -Inf） |
| 3 | max_reduce | PhaseA 列锦标赛→bank6@0 + PhaseB(EXTRACT_BROADCAST)→m@bank5 |
| 4 | maxsub | x' = x − m → bank2 |
| 5 | exp | merged P1\|P2 → eˣ′ @bank3（`ExpOp::compile_merged` 现成） |
| 6 | init_sum_acc | bank4@6(+0.0) → bank6@0（sum acc 清零，覆盖上阶段的列 max） |
| 7 | sum_reduce | 多 word：acc 走 bank6 wbe=lane0 纪律 → S@bank5（op 实现） |
| 8 | norm | magic x0 → Newton×3 → y = e×inv @bank3 |
| 9 | downcast | 逐 word：bank4@6(0)→bank7 整字清 + FPtoFP fp32→fp16 dest_low（wbe=0x3333） |
| 10 | store | STBAXI：bank7 → DDR |

## bank 布局

| bank | 内容 |
|---|---|
| 0 | exp scratch（k@200 / scale@201，与 exp LSU 相同约定） |
| 1 | exp Remez 系数 c4..c0 @0..4；@[5..] exp scale 写回 |
| 2 | 输入 x：fp16 dest_low → upcast 后 fp32 → maxsub 后 x′ |
| 3 | eˣ′，norm 后 y fp32 |
| 4 | 常量 20 words（见下） |
| 5 | m/S 广播 @0 |
| 6 | max col-acc@0 / sum acc@0 / Newton x_n@0；PhaseB 标量 @20..27 |
| 7 | 输出 y fp16 dest_low（高 16 位恒 0；meta out_bank=7） |

bank4 常量（fp32 位模式，全部 LDB 预载）：

```
@0..7   exp SSOT：log2e / 127 / 23 / 0.5 / 1.0 / int1 / int0(==+0.0f) / sqrt2
@8      2.0f（Newton）
@9      MAGIC = 0x7EF311C7（x0 = MAGIC - bits(S)）
@10..13 exp k-flush：-126.0 / 127.0 / +Inf / RN 魔法字（勿占！）
@15..18 lane 掩码 [1,0,0,0]..[0,0,0,1]（kBankConstMaskBase=15；原 @10-13 与 k-flush 冲突挪此）
@19     -Inf（stage_2 max acc 初值）
```

**掩码挪位**：`op/softmax/softmax_op.cpp::kBankConstMaskBase` 已 10→15。
op 独立 pack（pack_softmax_rtl_case.py）不随仓同步改的话，其独立跑批 flow 不受影响（不在本仓构建）；

LSU 链路 emit 侧与 hbm 数据侧都引用 15，保持一致。

## stage 映射（streaming，W>128；W=1147 共 104 个）

段粒度 128 elems = 32 fp32 words = 16 dense words（更大段会在 max_reduce / downcast 的
flat-unroll 处爆 IQ 128）。子段数 = ceil(padded_w/128)，W=1147 → pad 1152 → 9 段。

| Pass | stages | 内容 |
|---|---|---|
| Load | 0 | LDBAXI：bank1=coeff / bank7=x dense(144w) / bank4=const |
| Pass1 max | 1..19 | init_max + 9×(upcast_dense + max_reduce[skip_phase_b]) + max_phaseB → m@bank5@0 |
| Pass2 sub+e+S | 20..66 | init_sum + 9×(upcast + maxsub + exp + sum_reduce[skip_broadcast] + downcast_x′→bank7) + sum_broadcast → S@bank5@0 |
| Pass3 norm+y | 67..102 | 9×(upcast_x′ + exp + norm + downcast_y→bank7) |
| Store | 103 | STBAXI：bank7 → DDR（144 words） |

- bank7 dense 打包：每 128bit word = lane0..3 各 32bit，lane l 低16=elem(8w+l)、高16=elem(8w+4+l)。
- upcast_dense / downcast_dense 是本目录新写的 flat 调度（`build_upcast_dense_sched` /
  `build_downcast_dense_sched`），read bank7 ↔ FPtoFP ↔ bank2/3，逐 dense word 展开。
- **m=0 是设计常态**：RTL max 链产出 m=0（bank5@0 从未被写 m），golden streaming 分支
  必须同语义 → `softmax_host_fp16_out(..., force_zero_max=true)`（`softmax_golden.h`
  新默认关参数；legacy golden 不受影响）。否则 fp32 链系统性差 ~1 ulp，宽行个别
  fp16 在 RN 边界翻转（W=1147 曾实测 smc_1/smc_7 各 1-2 处 1-ulp）。
- **flat body 尾 run 禁打 embed_end=1**：smi_iq_iic 的 lev1..6 loop 寄存器跨 segment 残留，
  前面跑过 embed=2 程序（maxsub/exp/sum/norm）后，flat 尾 embed_end=1 会误判"外层未结束"
  → EXE_ARRAY_INST 整段重放（ur_w0 双写 bank7 事故根因）。`emit_preprocess_embed_iq`
  新默认关参数 `flat_tail_no_embed_end`，仅 streaming 的 `flat_to_iq_files` 传 true；
  段终止由末尾 jump 指令承担，与 embed_end 无关。
- pad elems（W..padded_w）：fp16 -1000 → m=0 下 e≈0（exp k-flush），golden y=0，不占和。

## bank 布局（streaming 差异）

| bank | 内容 |
|---|---|
| 2 | 每子段 x/x′ fp32 @0..31（段内复用） |
| 3 | 每子段 e/y fp32 @0..31（段内复用） |
| 7 | dense x → x′ → y 原位覆写，@0..(words-1)；meta out_bank=7、out_words=144 |

其余 bank（0/1/4/5/6）与 legacy 相同。streaming 的 UR compare 只有 bank7 有 golden
（bank0-6 段间残留无 golden，SKIP）；DDR 比对 144 words 全量。

## dest_low 高 16 位（sigmoid 已踩实的坑，本用例继续沿用同一解）

`fptofp_array.v`：fp32→fp16 dest_low 时 D 线高 16 位 = `output_data_r` 寄存器残留
（上一条 FPtoFP 的输出），**不是 SRAM 原值**。整字写会带进残留。
解法（stage_9 内自成闭环，无额外相位）：
1. 每 word 先把 bank4@6(+0.0) 整字写 bank7@w；
2. 终写 FPtoFP dest_low 只用 `wbe=0x3333`（每 lane 低 2 字节），残留被字节掩码挡住；
3. 首 step 的残留同理被掩码隔离，天然安全。

## 跑法

```bash
# 环境（仓库根目录）
source bootenv
./1_ip/GPLPU/v1.0/2_verification/aiacc/testbench/scripts/configure_workspace.py

cd 1_ip/GPLPU/v1.0/3_tool/tvgen/load_store_v3/
./run_rtl_test_v3.sh softmax --seed 20260712         # 默认 W=16 elems（4 words/SMC）
LSU_W=100 ./run_rtl_test_v3.sh softmax --seed 20260712   # legacy 放大（25 words；看门狗默认 60000）
SOFTMAX_MAX_CYCLES=80000 LSU_W=100 ./run_rtl_test_v3.sh softmax  # 手动看门狗

# streaming（W>128 自动进入；看门狗必须随 stage 数放大）
SOFTMAX_MAX_CYCLES=80000  LSU_W=129  ./run_rtl_test_v3.sh softmax --seed 20260712  # 2 子段冒烟
SOFTMAX_MAX_CYCLES=120000 LSU_W=256  ./run_rtl_test_v3.sh softmax --seed 20260712  # 2×128
SOFTMAX_MAX_CYCLES=200000 LSU_W=1147 ./run_rtl_test_v3.sh softmax --seed 20260712  # 9 子段 104 stage
```

- `LSU_W`：每 SMC 行元素数。W≤128 走 legacy（自动向上取整到 4 的倍数）；W>128 走
  streaming（padded 到 128 的倍数子段，dense words = padded/8）。pad 行为依赖 exp
  k-flush（e=0）。
- golden = host fp16 语义逐 lane stable softmax（`softmax_golden::softmax_host_fp16_out`，
  Newton×3 + ADDTREE8 配对镜像；streaming 额外 `force_zero_max=true` 对齐 RTL m=0 常态），
  bank7（legacy dest_low / streaming dense）严格 hex 比对。
- 回归时 mul/sigmoid 必须仍过（run_rtl_test_v3.sh 只做了条件附加）。
