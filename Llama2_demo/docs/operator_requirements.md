# 算子需求

> 来源：飞书文档《算子需求(新)》（https://rcnmo5nvxocd.feishu.cn/wiki/ObnCwRhASiOwu7kubEbcorarnOb），
> 2026-09-28 同步到本仓（含文中 6 张多维表格的完整记录与相关评论）。
> `iq_map.py` 的 shape/dtype 逐行对齐本文 §2/§3/§4/§5
> （唯一增补：Rsqrt 另登记 in1 magic LUT 输入，见 §6）。

## 1. 算子要求

输入地址固定：

- in0: `0x0000_0000`，in1: `0x1000_0000`，in2: `0x2000_0000`，in3: `0x3000_0000`，
  in4: `0x4000_0000`，in5: `0x5000_0000`，in6: `0x6000_0000`
- out0: `0x7000_0000`，out1: `0x8000_0000`

## 2. Prefill 阶段

| 算子 | 属性 | 输入 | 输出 | 说明 | 负责人 |
|---|---|---|---|---|---|
| RMSNorm | eps = 1.0e-5 | in0: 1x256x4096xf16<br>in1: 1x1x4096xf16 | out0: 1x256x4096xf16 | 会有2次调用 | 见拼接算子（§5） |
| MatMul_NT_w4f16 | | in0: 1x256x4096xf16<br>in1: 4096x4096xuint4 (uint4权重)<br>in2: 4096x32xf16 (scale)<br>in3: 4096x32xuint4 (zp) | out0: 1x256x4096xf16 | QKVO，会有4次调用 | 张文扬 |
| Gather | axis = 0 | in0: 256x128xf16<br>in1: 256xi32 (indice) | out0: 256x128xf16 | Cos/Sin表，会有2次调用 | 不需要（Host 端实现） |
| Rope | | in0: 1x256x32x128xf16<br>in1: 1x256x1x128xf16 (cos)<br>in2: 1x256x1x128xf16 (sin) | out0: 1x256x32x128xf16 | | 见拼接算子（§5） |
| MatMul_qk_f16 | | in0: 1x256x32x128xf16<br>in1: 1x256x32x128xf16 | out0: 1x32x256x256xf16 | | 王俊驰 |
| MatMul_xv_f16 | | in0: 1x32x256x256xf16<br>in1: 1x256x32x128xf16 | out0: 1x256x32x128xf16 | | 王俊驰 |
| Softmax_f16 | axis = -1 | in0: 1x32x256x256xf16 | out0: 1x32x256x256xf16 | | 杨凯程 |
| Add | 注意 c 维度广播 | in0: 1x32x256x256xf16<br>in1: 1x1x256x256xf16 | out0: 1x32x256x256xf16 | | 孙浩南 |
| Add | | in0: 1x256x4096xf16<br>in1: 1x256x4096xf16 | out0: 1x256x4096xf16 | 会调用2次 | 孙浩南 |
| MatMul_NT_w4f16 | | in0: 1x256x4096xf16<br>in1: 11008x4096xuint4<br>in2: 11008x32xf16 (scale)<br>in3: 11008x32xuint4 (zp) | out0: 1x256x11008xf16 | 会调用2次 | 张文扬 |
| SiLU | | in0: 1x256x11008xf16 | out0: 1x256x11008xf16 | | 杨凯程 |
| Mul | | in0: 1x256x11008xf16<br>in1: 1x256x11008xf16 | out0: 1x256x11008xf16 | | 何佳宝 |
| MatMul_NT_w4f16 | | in0: 1x256x11008xf16<br>in1: 1x4096x11008xuint4<br>in2: 1x4096x86xf16 (scale)<br>in3: 1x4096x86xuint4 (zp) | out0: 1x256x4096xf16 | | 张文扬 |
| Gather | | in0: 32000x4096xf16<br>in1: 256xint32 (indice) | out0: 256x4096xf16 | | 不需要（Host 端实现） |

## 3. Decode 阶段

| 算子 | 属性 | 输入 | 输出 | 说明 | 负责人 |
|---|---|---|---|---|---|
| RMSNorm | eps = 1.0e-5 | in0: 1x1x4096xf16<br>in1: 1x1x4096xf16 | out0: 1x1x4096xf16 | 会有2次调用 | 见拼接算子（§5） |
| MatMul_NT_w4f16 | | in0: 1x1x4096xf16<br>in1: 4096x4096xuint4 (uint4权重)<br>in2: 4096x32xf16 (scale)<br>in3: 4096x32xuint4 (zp) | out0: 1x1x4096xf16 | QKVO，会有4次调用 | 张文扬 |
| Gather | axis = 0 | in0: 256x128xf16<br>in1: 1xi32 (indice) | out0: 1x128xf16 | Cos/Sin表，会有2次调用 | 不需要（Host 端实现） |
| Rope | | in0: 1x1x32x128xf16<br>in1: 1x1x1x128xf16<br>in2: 1x1x1x128xf16 | out0: 1x1x32x128xf16 | | 见拼接算子（§5） |
| MatMul_qk_f16 | | in0: 1x1x32x128xf16<br>in1: 1x256x32x128xf16 | out0: 1x32x1x256xf16 | | 王俊驰 |
| MatMul_xv_f16 | | in0: 1x32x1x256xf16<br>in1: 1x256x32x128xf16 | out0: 1x1x32x128xf16 | | 王俊驰 |
| Softmax_f16 | axis = -1 | in0: 1x32x1x256xf16 | out0: 1x32x1x256xf16 | | 杨凯程 |
| Add | | in0: 1x32x1x256xf16<br>in1: 1x1x1x256xf16 | out0: 1x32x1x256xf16 | | 孙浩南 |
| Add | | in0: 1x1x4096xf16<br>in1: 1x1x4096xf16 | out0: 1x1x4096xf16 | 会调用2次 | 孙浩南 |
| MatMul_NT_w4f16 | | in0: 1x1x4096xf16<br>in1: 11008x4096xuint4<br>in2: 11008x32xf16 (scale)<br>in3: 11008x32xuint4 (zp) | out0: 1x1x11008xf16 | 会调用2次 | 张文扬 |
| SiLU | | in0: 1x1x11008xf16 | out0: 1x1x11008xf16 | | 杨凯程 |
| Mul | | in0: 1x1x11008xf16<br>in1: 1x1x11008xf16 | out0: 1x1x11008xf16 | | 何佳宝 |
| MatMul_NT_w4f16 | | in0: 1x1x11008xf16<br>in1: 1x4096x11008xuint4<br>in2: 1x4096x86xf16 (scale)<br>in3: 1x4096x86xuint4 (zp) | out0: 1x1x4096xf16 | | 张文扬 |
| Gather | | in0: 32000x4096xf16<br>in1: 1xint32 | out0: 1x4096xf16 | | 不需要（Host 端实现） |

## 4. LM Head

MatMul_NT_f16：输入 in0: 1x4096xf16，in1: 32000x4096xf16，输出 out0: 1x32000xf32。
负责人：张文扬、何佳宝。

## 5. 拼接算子

### 5.1 RMSNorm

$$\bar{x}_i = \frac{x_i}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon}} \cdot \gamma_i$$

Prefill 阶段：

| 算子 | 属性 | 输入 | 输出 | 负责人 |
|---|---|---|---|---|
| ReduceMean(x^2) | + 1.0e-5 | in0: 1x256x4096xf16 | out0: 1x256x1xf16 | 冯海峻 |
| Rsqrt | | in0: 1x256x1xf16 | out0: 1x256x1xf16 | 刘磊 |
| Mul | -1 维度广播 | in0: 1x256x4096xf16<br>in1: 1x256x1xf16 | out0: 1x256x4096xf16 | 何佳宝 |
| Mul | 1 维度广播 | in0: 1x256x4096xf16<br>in1: 1x1x4096xf16 (权重) | out0: 1x256x4096xf16 | 何佳宝 |

Decode 阶段：

| 算子 | 属性 | 输入 | 输出 | 负责人 |
|---|---|---|---|---|
| ReduceMean(x^2) | + 1.0e-5 | in0: 1x1x4096xf16 | out0: 1x1x1xf16 | 冯海峻 |
| Rsqrt | | in0: 1x1x1xf16 | out0: 1x1x1xf16 | 刘磊 |
| Mul | -1 维度广播 | in0: 1x1x4096xf16<br>in1: 1x1x1xf16 | out0: 1x1x4096xf16 | 何佳宝 |
| Mul | | in0: 1x1x4096xf16<br>in1: 1x1x4096xf16 (权重) | out0: 1x1x4096xf16 | 何佳宝 |

### 5.2 RoPE

```python
# X (1x256x32x128xf16), Cos (1x256x1x128xf16), Sin (1x256x1x128xf16)
X1, X2 = X[..., :64], X[..., 64:]
rotate_half = cat(-X2, X1, axis=-1)
Y = X * Cos + rotate_half * Sin
```

Prefill 阶段：

| 算子 | 输入 | 输出 | 负责人 |
|---|---|---|---|
| RotateHalf | in0: 1x256x32x128xf16 | out0: 1x256x32x128xf16 | 李思颖 |
| Mul | in0: 1x256x32x128xf16<br>in1: 1x256x1x128xf16 | out0: 1x256x32x128xf16 | 何佳宝 |

Decode 阶段：

| 算子 | 输入 | 输出 | 负责人 |
|---|---|---|---|
| RotateHalf | in0: 1x1x32x128xf16 | out0: 1x1x32x128xf16 | 李思颖 |
| Mul | in0: 1x1x32x128xf16<br>in1: 1x1x1x128xf16 | out0: 1x1x32x128xf16 | 何佳宝 |

## 6. 补充说明（来自文档评论，陈止月）

> 注：飞书原文 §2/§3 中 down-proj（最后一个 MatMul_NT_w4f16）的 scale/zp 写作
> `1x4096x84`，已更正为 `1x4096x86`（K=11008、group=128 时组数为 11008/128=86，
> 与 `test/operators.py` 一致）。

- Gather 算子在 Host 端实现。
- Rsqrt 在 `iq_map.py` 中另登记一个输入 in1: 128xuint8（magic LUT，OEM 常数表，
  prefill/decode 相同）；128B 完整表布局是按 OEM 64B 交付内容外推的假设
  （README §未验证假设 R3，待与负责人刘磊确认）。
- MatMul_w4fp16：
  - in0: 1x256x4096xf16 (M, K)
  - in1: 4096x4096xuint4 (uint4权重) (N, K)
  - in2: 4096x32xf16 (scale)
  - in3: 4096x32xuint4 (zp) => 4096x32x128xuint4 (zp)
  - out0: 1x256x4096xfp16
- MatMul_fp16（QK^T）：
  - in0: 1x256x32x128xf16 => 1x32x256x128xf16
  - in1: 1x256x32x128xf16 => 1x32x128x256xf16
  - out0: 1x32x256x256xf16
- MatMul_fp16（×V）：
  - in0: 1x32x256x256xf16 => 1x32x256x256xfp16
  - in1: 1x256x32x128xf16 => 1x32x256x128xfp16
  - out0: 1x256x32x128xf16
- MatMul_lmhead：
  - in0: 1x4096xf16
  - in1: 32000x4096xf16
  - out0: 1x32000xf32
