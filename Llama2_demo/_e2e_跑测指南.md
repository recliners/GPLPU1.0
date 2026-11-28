# 板上生成测试 · 跑测指南（2026-11-26）

环境：`ssh zwzbupt-1021` → `cd /home/zwz/llama2_demo`（模型 `/home/zwz/models/Llama-2-7B-AWQ`，板卡 U280）

## 用法

```bash
python3 _gen_demo.py "Once upon a time" 8 2>&1 | tee _gen_run.log
```

结尾打印 `[prompt]` / `[output]` / `[token ids]`；输出是连贯英文续写即正常（贪心解码，同 prompt 结果确定）。

## 参数

| 参数 | 含义 | 默认 |
|---|---|---|
| argv1 | 输入 prompt | `"Hello"` |
| argv2 | decode 次数（总生成 = 该值 + 1，第 1 个 token 由 prefill 出） | 8（每次 ≈240s，≈34min） |

环境变量（库默认已是生产档，**一般不用设**；要关必须显式 `=0`，`env -u` 无效）：

| 变量 | 默认 | 说明 |
|---|---|---|
| `LLAMA2_W4_RESIDENT` | 1 | W4 权重常驻 HBM；`=0` 走旧镜像路径（回归用） |
| `LLAMA2_F2_NROWS` | 1 | F2 批量发射 |
| `LLAMA2_IQ_BATCH` | 1 | B1 指令链 |
| `LLAMA2_TB_SETTLE` | 1e-4 | 复位后 settle 快档 |
| `LLAMA2_NO_AUTO_RESET` | 1 | 出错保现场不自动复位；`=0` 恢复自动复位 |
| `LLAMA2_W4_FORCE_UPLOAD` | — | `=1` 强制全量重传权重（调试用） |

## 注意

- 同条件跑两次、结果一致才算数；
- 跑测期间板上不要并行其他任务；
- 报错时现场自动保留，不要自行复位/重烧，留日志联系维护人。

## 深度验收（可选）

```bash
python3 _lmhead_e2e_check.py        # 逐 token 对拍 host 参考，需要量化证据时用
```
