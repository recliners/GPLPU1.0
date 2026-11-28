# MatMul_NT_w4f16 FPGA 上板工作区（阶梯 6，sparse 路由版）

目标形状（Llama2-7B-FFN，gs=128，f16 稠密输出，N 按 32 列/tile 主机循环）：

| name | M | K | N | tiles | tensor 集 (tensors/) | stage case (cases/) | 打包 (pkgs/) |
|---|---|---|---|---|---|---|---|
| gate_up_pre | 256 | 4096 | 11008 | 344 | m256_k4096_n11008 | gate_up_pre_sparse_t0 (4166 stages) | gate_up_pre_t0 |
| down_pre    | 256 | 11008 | 4096 | 128 | m256_k11008_n4096 | down_pre_sparse_t0 (11186 stages) | down_pre_t0 |
| gate_up_dec | 1 | 4096 | 11008 | 344 | m1_k4096_n11008 | gate_up_dec_sparse_t0 (35 stages) | gate_up_dec_t0 |
| down_dec    | 1 | 11008 | 4096 | 128 | m1_k11008_n4096 | down_dec_fpga_sparse (89 stages) | down_dec_t0 |

gate/up 两个中 M 相同的 gate 与 up 形状完全一致（M=256 都是 256×11008×4096，M=1 同）——
一套 case/bundle 同时覆盖两个。

> **📦 slim tarball 格式说明**：dist 包内大量重复文件（M=256 的数千个 compute stage
> IQ 完全相同；tiles 里 a_tensor/zeros 跨 tile 完全相同）已替换为指向
> `case/_farm/<sha256>` 或 `tiles/_farm/<sha256>` 的相对符号链接——内容为唯一实体，
> 按 sha256 内容寻址，与原始文件逐字节一致。`tar xf` 正常解包即可；runner 读文件时
> 内核自动解引用，无需任何改动。`run_n_tiles.sh` 已用 `cp -aL`（解引用拷贝）配套。
> 二次拷贝：`rsync -a`（保留链接）或 `scp -r`（解引用成实文件）均安全。
> 校验：`sha256sum -c PACKAGE_SHA256SUMS.txt` 跟随符号链接，照常通过。

> **⚠️ 必须用 sparse case（`*_sparse_t0` / `MM_SPARSE_S4567=1`）**：当前 bitstream 的
> RtoVR 稀疏掩码（`USE_RTOVR_SPARSE_MASK`）会掩掉 ur_rdata_1→s4567 的广播；dense 路由的
> case 上板输出全 0（定位过程见 git log / w4f16-board-allzero-debug）。所有镜像内容与
> dense **完全相同**（hbm_init 逐字节一致），差异仅在 IQ 指令的 replay 路由。
> 稀疏/稠密判别：compute stage 内 `iq_shiftup.hex` 行数 **65=sparse / 33=dense**。

> **🔧 2026-10-22 B 列窗修复（重要）**：生成器 `pack_b_transpose_dense_kchunk` 此前索引
> B 用裸列号、漏加 `col_base`，导致 **tile≥1 镜像的 B 全是第 0..31 列**（golden 一直正确，
> 故该 bug 上板表现为比对 FAIL，可检出；tile0 不受影响）。已修复并**全量重生成 944 个
> tile bundle**——golden/a/scale/zp/zeros 与旧版逐字节一致，仅 tile≥1 的 b 段改变
> （合成列号张量决定性验证：每 tile 的 b/zp/scale 窗口恰好是 [32t, 32t+32)）。
> bundle 段格式同时切换到与 pkg 一致的 v2 global slot 布局（`slot_*.hex`，
> segments.json version=2）。**2026-10-22 00:32 前上传的旧 tarball 含坏 bundle，已废弃。**

## 产物结构

- `cases/<name>_sparse_t0/`：tile-0 全量 case（stage 树与 tile 无关——load 槽位地址、store
  落点、bank7 清零 stage 全部 tile 无关；仅镜像内容与 golden 随 tile 变）。
- `bundles/<name>/tile_XXXX/`：`segments/`（v2 global slot 布局：`slot_{a,b,scale,zp}_tensor.hex`
  + `slot_zeros.hex` + segments.json version=2，每输入 8 个 SMC 切片补零到统一步长 S 后拼接，
  可整目录替换包的 `case/hbm_data/`）、`golden/`（smc_*/output_bank）、`meta_v3.json`。
- `pkgs/<name>_t0/`：可直接上 U280（run_one_case.sh + runner + case）。runner 已内嵌
  `--dump-ordered`（见下）。
- `scripts/run_n_tiles.sh`：host 端 tile 循环（见下）。

## 上板 bring-up（在 zwz 主机）

```bash
# 1. 传包：scp -r pkgs/gate_up_dec_t0 zwz:~;  scp -r bundles/gate_up_dec zwz:~/gate_up_dec_t0/tiles
# 2. 单 tile（tile 0 = 包内自带 hbm_data/golden，无需 tiles/）：
cd ~/gate_up_dec_t0 && sudo ./run_one_case.sh
# 期望结尾： CASE PASS compared_smc=8
# 3. 顺序 fp16 输出落盘（物理拼接 → 逻辑 [M][32] 行主序，f16=2B LE）：
cd ~/gate_up_dec_t0 && sudo env "PATH=$PATH" python3 aiacc_u280_case_runner.py \
    --case case --dump-ordered out_tile0_f16.bin
# 4. 全量 tiles：
cp <workspace>/scripts/run_n_tiles.sh ~/gate_up_dec_t0/
cd ~/gate_up_dec_t0 && sudo ./run_n_tiles.sh 344
```

推荐顺序：gate_up_dec tile 0 单发（最小形状）→ gate_up_dec 全 344 → down_dec 全 128 →
gate_up_pre tile 0 → 全 344 → down_pre 全 128。

### 输出布局与 --dump-ordered

- 累加恒 fp32；M=1/8 输出精度由 `MM_OUT_DTYPE` 定（本 4 个 case 均 **f16**，经片上
  fptofp epilogue→bank6）；M=256 恒 f16。
- 物理 store 是 8-SMC 拼接布局：每 256B 块内 SMC s 占字节 [s*32, s*32+32)；组内列有
  3−n 反转（字节 4n = 列 4s+(3−n)）。**不是逻辑行主序**。
- runner `--dump-ordered PATH` 在比对通过后把回读数据重排为连续 `[m_rows][32]` LE
  二进制落盘（f16=2B/元），可直接 numpy `fromfile(dtype='<f2').reshape(M,32)` 读入，
  按 tile 顺序拼接即得完整 [M][N] 结果。

## 比对准则（无容差）

- runner 做 stitched-store 逐位比对（golden word 流 vs `dma_from_device` 回读；任何差
  1 bit 即 FAIL，记录 smc/line/actual/golden）。
- **已知会出现的偶发单-lane 1-ULP FAIL**：fp32 累加顺序差异落到 f16 舍入中点上
  （计划风险 #6，阶梯 4/5 各见 1 例；down_dec sparse 板上实测 7/8 PASS + smc_5
  lane1/col21 差 1-ULP，与 RTL 仿真同位置同方向）。出现单-lane FAIL 时用 fp64 裁判裁决
  （`|exact - golden|` vs `|exact - fpga|` 谁更近；历史裁决都是 1 ULP 内、生成器侧更
  贴近真值），不与打包/搬运 bug 混淆——真 bug 会是大面积系统性偏差。
- 抽样独立校验（numpy 从原始张量复算 vs bundle golden，非 golden-vs-golden）结果：
  - M=256：gate_up_pre t3/t200 全中，t343 单 lane 1-ULP（fp64 裁决 generator 侧对）；
    down_pre t1 全中，t127 单 lane 1-ULP（同裁决）。
  - M=1：9/9 spot SMC 全中（A/B 两候选累加序均逐位一致、padding 全零）。

## 验证状态（2026-10-21）

| case | RTL 仿真 UR | RTL 仿真 DDR | 板上 |
|---|---|---|---|
| gate_up_dec sparse t0 | 8/8 PASS | 8/8 PASS | — |
| down_dec sparse t0 | （此前已验） | — | 7/8 PASS + 1 lane 1-ULP（已知角） |
| m256 缩水 (K=256,N=32) sparse | 8/8 PASS | 8/8 PASS（256B burst 步进解读） | — |
| gate_up_pre / down_pre sparse t0 | 同 m256 结构，全量未跑（stage 数 4166/11186） | — | 待上板 |

## 复现/再生成

- 全量 stage case：`scripts/gen_stage_cases.sh`（任务 A，**env 必须加
  `MM_SPARSE_S4567=1`**）。tile bundle：`scripts/gen_tile_bundles.sh`
  （任务 B；单 tile 用 `scripts/mk_tile_bundle.py <name> <M> <K> <N> <tdir> <tile>`）。
- 环境：`MM_M/MM_OUT_DTYPE=f16/MM_MULTISTAGE=1/MM_GROUP_SIZE=128/MM_N/K_TOTAL`
  `MM_SLOT_MAP=fpga MM_N_TILE_START=<tile> MM_SPARSE_S4567=1`；bundles 另加
  `MM_CASE_IMAGE_ONLY=1`。
- 生成器二进制 `bin/gen_w4f16_check`（tvgen 一行 g++ 可重编，源见
  `load_store_v3/MatMul_NT_w4f16/`）。张量 `tensors/` 由 `gen_ext_tensors.py` seed=42 生成。
