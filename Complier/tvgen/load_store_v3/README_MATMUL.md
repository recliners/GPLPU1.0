# MatMul_f16 / MatMul_NT_w4f16 用例说明

本文件对应分支 `share/matmul-f16`。它基于 `sub-v422-experiment`，在其上补全了两个
矩阵乘算子的 L-C-S 生成器、IQ 微指令与仿真用例打通所需的全部改动。

## 1. 内容清单

| 路径 | 说明 |
| --- | --- |
| `3_tool/tvgen/op/matmul_f16/` | `MatMul_f16` 算子实现（fp16 × fp16 → fp32/fp16） |
| `3_tool/tvgen/op/matmul_nt_w4f16/` | `MatMul_NT_w4f16` 算子实现（A 非转置，B 为 4bit 量化 + group scale/zp） |
| `3_tool/tvgen/load_store_v3/MatMul_f16/` | 该算子的 LSU 路径与用例生成器入口 |
| `3_tool/tvgen/load_store_v3/MatMul_NT_w4f16/` | 同上，另含外部张量生成与 golden 复算脚本 |
| `3_tool/tvgen/load_store_v3/run_rtl_test_v3.sh` | 增加两个算子的分派 |
| `3_tool/tvgen/load_store_v3/lsu_op_base.{h,cpp}` | 新增 `store_gr_intlv_addr`（store 侧可独立于 load 设 intlv） |
| `3_tool/tvgen/load_store_v3/verify_ddr_v3.py` | DDR 比对适配 |
| `2_verification/aiacc/testbench/sim/package_case_to_fpga.py` | 用例打包成 U280 FPGA 可跑的形式 |
| `2_verification/aiacc/testbench/sim/aiacc_u280_case_runner.py` | 上者打包时复制进包的 runner |
| `2_verification/general_tb_hw/tb_aiacc_top_v04_f_multi_stage.v` | `MAX_MULTI_STAGES` 512 → 12288 |
| `1_cell/SMI/smi_ds_t.v` | 新增 `cri_ds_t[1]` bypass 与 `PACE_BEATS/PACE_GAP` 节拍参数 |
| `2_verification/.../sim/MatMul_NT_w4f16/tensors_k11008_gs128/` | K=11008/gs=128 的真实权重切片，供大 K 用例使用 |

两个 RTL/TB 改动不是可选项：`smi_ds_t.v` 的 bypass 是非转置 A 通路的前提；TB 的
`MAX_MULTI_STAGES=12288` 是 M=256/K=11008 用例（约 11183 个 stage）的必要条件。

## 2. 前置条件

生成器编译依赖整个 tvgen 树（`find op -name "*.cpp"` + `iq/` + `app/`），
因此**不能只取这几个目录独立编译**，必须拿到完整仓库。

```bash
git fetch origin
git checkout share/matmul-f16
```

`run_rtl_test_v3.sh` 会自动 source `2_verification/aiacc/testbench/scripts/smsim/env_smtools.sh`
来获得 `smsim`；仿真本身还需要 VCS + Verdi 的 module 环境（在你的 shell 里自行 load）。

## 3. 跑 MatMul_f16

```bash
cd 1_ip/GPLPU/v1.0/3_tool/tvgen/load_store_v3
./run_rtl_test_v3.sh MatMul_f16 --seed 20260922
```

脚本 5 步：编译生成器 → 生成用例 → `smsim -s aiacc_ms` → UR 比对 → DDR 比对。
用例落在 `2_verification/aiacc/testbench/sim/MatMul_f16/lcs/`，该目录每次运行都会
先删后重建，是纯产物，不要提交。

## 4. 跑 MatMul_NT_w4f16

常规规模（K 从 {64,128,256,512} 里按 seed 选）：

```bash
./run_rtl_test_v3.sh MatMul_NT_w4f16 --seed 20260922
```

大 K（prefill 目标）用例——只有 `MM_M=256` 时才会从 {4096, 11008} 里选 K：

```bash
MM_M=256 ./run_rtl_test_v3.sh MatMul_NT_w4f16 --seed 20260922
```

用仓库里带的 K=11008 真实权重切片跑：

```bash
MM_M=256 MM_N=64 MM_GROUP_SIZE=128 K_TOTAL=11008 \
MM_TENSOR_DIR=$PWD/../../../2_verification/aiacc/testbench/sim/MatMul_NT_w4f16/tensors_k11008_gs128 \
  ./run_rtl_test_v3.sh MatMul_NT_w4f16 --seed 1
```

生成更多外部张量 / 离线复算 golden：

```bash
python3 MatMul_NT_w4f16/gen_ext_tensors.py <out_dir> [K] [GS] [M] [seed] [N]
python3 MatMul_NT_w4f16/check_golden_k11008.py <case_dir> [tensor_dir]
```

`check_golden_k11008.py` 的第二个参数默认从脚本位置推导，也可用 `MM_TENSOR_DIR` 覆盖。

## 5. 可调环境变量

| 变量 | 作用 |
| --- | --- |
| `MM_M` / `MM_N` | 输出矩阵行 / 列数（默认 8 / 64） |
| `K_TOTAL` | K 总长；显式设置可跳过按 seed 的自动挑选 |
| `MM_GROUP_SIZE` | w4f16 的量化 group size |
| `MM_K_BATCH` | 每拍处理多少 K |
| `MM_N_TILE_START` | N 方向 tile 起始（验列窗时有用，建议 tile>0 单独复算） |
| `MM_SLOT_MAP` | slot 映射口径（默认 `rtl`） |
| `MM_OUT_DTYPE` | 输出 dtype（`f16` 走 fp16 输出路径） |
| `MM_STORE_INTLV` | store 侧 intlv 步进 |
| `MM_TENSOR_DIR` | 外部张量目录 |
| `MM_LOAD_CYCLES` / `MM_COMPUTE_GAP` | load / compute 的节拍 pacing |
| `MM_DUMP_GOLDEN_BLOCKS` | dump golden 分块 |
| `MM_MULTISTAGE` | 由 `run_rtl_test_v3.sh` 置 1，输出 multisage 布局 |

默认值见 `MatMul_NT_w4f16/matmul_nt_w4f16_lsu_op.cpp` 中各 `getenv` 处。

## 6. 打包到 FPGA

```bash
cd 1_ip/GPLPU/v1.0/2_verification/aiacc/testbench/sim
python3 package_case_to_fpga.py MatMul_NT_w4f16   # 详细参数见 -h
```

产物落在 `sim/fpga_pkg/<case>_fpga_<时间戳>/`，含 case 数据、`run_one_case.sh`、
`PACKAGE_INFO.txt` 与 SHA256 清单。`fpga_pkg/` 是生成目录，已加入 `.gitignore`。

## 7. 注意

- 仓库根目录新增了 `.gitignore`，挡住 `out/`、`build/`、`results.aiacc_*/`、
  `lcs/smi_iq_inst/stage_*/`、`fpga_pkg/`、波形与 `__pycache__` 等产物。
  **`results.aiacc_ms.*` 和逐 stage 的 IQ dump 单次运行可达数十 GB**，没有这层保护时
  切勿 `git add .`。
- 大 K 用例运行前建议确认 TB 的 `MAX_MULTI_STAGES`（本分支已放宽到 12288）；
  超出会被静默截断。
- `wave_fsdb_aiacc_top_f_multi_stage.do` 在本分支保持启用（可出波形）。大 K 用例
  跑得久、fsdb 也大，想省时间和磁盘的话把它临时改名为 `.do.off` 即可，不要提交这个改名。
