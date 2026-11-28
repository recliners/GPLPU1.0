# llama2_demo

Llama2-7B w4f16 算子**上板验证**项目。模型按 AWQ w4f16 量化（group=128，
非对称反量化 `w=(q-z)*s`）在 AIACC U280 FPGA 卡上运行；本仓提供算子的
numpy 参考实现、golden 数据生成与上板比对测试流程。

每个算子是固定 shape 的计算，以 IQ（128-bit 微指令序列）形式交付：执行时从
HBM 读数、片内计算、写回 HBM，输入/输出的 HBM 基址可配置。算子需求表
（[docs/operator_requirements.md](docs/operator_requirements.md)，同步自
[飞书文档](https://rcnmo5nvxocd.feishu.cn/wiki/ObnCwRhASiOwu7kubEbcorarnOb)）
定义了 Prefill（§2）、Decode（§3）、LM head（§4）各阶段算子的 shape/dtype 与
负责人，RMSNorm/RoPE 的分解算子见 §5。

## 代码提交

本项目采用简单代码管理，大家可以直接push代码到main分支，如下：

``` shell
# clone代码，注意要在个人设置里面添加ssh公钥
git clone ssh://gitea@103.76.62.161:1022/Toolchain/llama2_demo.git

# commit with signoff
git commit -s

# push
git push origin HEAD:main
```

## 目录结构

- `iq_map.py` — IQ 映射表：全部算子（prefill 16 + decode 16 + common 1，共 33 条
  登记项，另有 1 条示例条目 `prefill/sample`）的输入/输出 shape、dtype、负责人与
  IQ 文件路径的单点注册表。shape/dtype 逐行对齐
  [算子需求表](docs/operator_requirements.md) §2/§3/§4/§5。
- `test/operators.py` — 各算子的 numpy 参考实现（host 侧 golden 模型，
  内部 f32 累加、写回 f16；w4 反量化遵循 AWQ group=128 非对称 `w=(q-z)*s`）。
- `test/test_iq_board.py` — 测试套件：golden 数据生成 + 上板流程 + pytest 入口。
- `u280.py` — U280 板卡驱动接口。
- `llama2.py` — 端到端推理流程：加载 safetensors 权重（AWQ GEMM 布局重打包为
  硬件 MatMul_NT 布局）、上传 HBM（4KB 对齐 bump 分配器）、编排 prefill/decode
  算子调用链。`run_prefill`/`run_decode` 已实现并共用 `_forward_layer`（逐层
  KV cache、xa/xb 乒乓、临时 buffer 即用即放），交互式 chat 主循环在 `__main__`；
  待 U280 驱动落地后上板联调。
- `llm_read.py` — safetensors checkpoint 读取（多文件 key 索引）。
- `docs/operator_requirements.md` — 算子需求表（同步自飞书文档）。
- `IQ/` — 各算子负责人交付的 IQ hex 文件（`iq_map` 中 `iqfile` 字段指向此处）。

## 环境

Python 3.10+，单算子测试依赖 `numpy` 与 `pytest`；端到端流程（`llama2.py`）
另需 `safetensors` 与 `transformers`。仓库无包结构，测试入口会自行把仓库根与
`test/` 补进 `sys.path`，直接在仓库根目录运行即可。

## 用法

```bash
# 交付清单视图：全部登记项 + IQ 文件存在性 + 结构自检
python3 iq_map.py

# host 侧 golden 自检（无需板卡）
python3 test/test_iq_board.py --host
python3 test/test_iq_board.py prefill --host          # 只跑某 phase
python3 test/test_iq_board.py --list                  # 列出全部用例

# pytest（无需板卡）：golden 自检 + 与 cases/*.npz 的逐字节交叉比对（npz 缺失则 skip）
pytest test/test_iq_board.py -v

# 上板流程（需要 U280 与驱动实现）
python3 test/test_iq_board.py                         # 全部用例
python3 test/test_iq_board.py prefill reduce_mean_square

# 端到端 Demo（prefill/decode 已实现，待驱动联调；需要 U280、safetensors 权重与 transformers）
python3 llama2.py --model_path <safetensors 权重目录>
```

## 约定

- **IQ hex 格式**：每行一个 16B，高字节在前；装载时逐行反转为硬件小端
  （解析只校验 hex 合法性，不强制行宽）。`iq_map.load_all_iq()` 把所有已交付
  IQ 装载到对应条目的 `iq` 成员（bytes，可直接提交 IQP1）。
- **交付流程**：负责人将实现好的 IQ 文件放入 `IQ/`，并在 `iq_map.py` 对应条目
  填写 `iqfile` 相对路径（默认 `""` 表示未交付）。未交付的条目上板时自动
  `CASE SKIP`，不算失败。
- **通过标准**：仅当 HBM 读回输出与 numpy 参考逐元素误差 ≤ ±0.01 才
  `CASE PASS`；DONE=1 / 中断 / RTL_VERSION 正确均不构成通过证据。
- **常量固化原则**（ADR-0002）：shape/索引/长度在 IQ 生成期固化，运行时不从
  HBM 读取；相同 shape 的多次调用共用同一份 IQ（如 QKVO×4、gate/up×2、残差
  Add×2）；每次 execute 提交的 IQ 包 ≤1024 条 128-bit IQ（IQP1 上限）。
- **命名追踪链**：`case` 命名为 golden 用例名去掉 phase 前缀（用例名 =
  `{phase}_{case}`），使 需求表 → numpy 参考（`test/operators.py`）→ golden
  用例（`cases/{phase}_{case}.npz`）→ IQ 文件 全链路可追踪。

## 未验证假设

代码中以 `UNVERIFIED` 标记、尚未 spike 验证的假设：

- **R1** — 同一份 IQ 可在装载时改写 HBM 基址后多次复用（`U280.adjust_addr`；
  decode 每步对 K/V cache 槽位地址的改写也依赖 R1）。R1 spike 通过前，
  一切复用均为假设。
- **R2** — Gather 的 indices 假设为运行时 HBM 数据。
- **R3** — rsqrt magic LUT 的 128B 完整表布局：OEM 交付内容只有 4 个 f16
  常数各 8 lane (64B)，`llama2.py` 按同一模式外推到各 16 lane (128B)，
  待与算子 owner 确认。
- **Q-W4** — uint4 权重/zp 的物理 HBM 打包布局未定；当前按逻辑视图
  （uint8 承载，1B/元素）发送，规范落地后需改为打包字节流。
- **Q-PAR** — 8-SMC 分片方式未定。
- **Q-RMS / Q-ROPE** — RMSNorm/RoPE 分解算子（需求表 §5）的完整性待确认。

## 路线图：接入 HuggingFace AWQ 权重，跑通完整 Demo

当前本仓覆盖**单算子验证**；端到端 Demo（接入 HuggingFace 上的 Llama2-7B AWQ
权重 `TheBloke/Llama-2-7B-AWQ`，group=128、`zero_point=true` 非对称量化，
输入一句话、自回归生成到 EOS）已在 `llama2.py` 中实现权重加载/布局转换、
prefill/decode 编排与 chat 主循环，**待 U280 驱动实现后联调**。目标流程：

1. **加载**：Python + safetensors 解析 checkpoint，将权重布局转换为算子定义的
   HBM 布局，一次性 H2C DMA 上传（约 3.4GB）；embedding 与 lm_head 保持 f16。
2. **Prefill**：transformers tokenize 后，对 prompt 做一次固定 shape 256 的前向。
3. **Decode**：自回归循环，每步 1 token，KV cache 固定 256 槽（prompt + 生成
   合计上限 256）；每步 host 侧需生成 attention mask、写入新 token id、改写
   K/V 投影输出地址（依赖 R1）。
4. **LM head**：片上 `MatMul_NT_f16` 输出 f32 logits，C2H 读回后 host 做贪心
   argmax + EOS 判断。

前置依赖：权重打包已按 `pack_uint4` 约定（偶数下标低 nibble）在 `llama2.py`
实现，物理布局正确性仍待 Q-W4 确认；8-SMC 分片方式（Q-PAR）与 decode 地址
改写（R1）仍阻塞上板。

