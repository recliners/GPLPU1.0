# Llama2-7B TV prepare

两级目录：**Llama 算子 → 底层原语**。

```text
llama2_7b_data_prepare/
├── prepare_llama2_7b.sh
├── common.sh
├── cat/cat/prepare_site.sh
├── rotary/mul/prepare_site.sh
├── act_fn/mul/prepare_site.sh
└── lnorm/
    ├── rsqrt/prepare_site.sh
    └── weight/prepare_site.sh
```

落盘（全在 sim 下）：

```text
sim/llama2_7b/<llama_op>/<primitive>/<site>/
├── site_meta.env / prepare.log / run*.log / site_summary.log
├── p00/
├── p01/
└── ...
sim/lists/llama2_7b_<llama_op>_<primitive>_<site>.list
sim/llama2_7b/_batch/          # 仅批量汇总（可选）
```

## 用法

```bash
# cat
bash 3_tool/tvgen/scripts/llama2_7b_data_prepare/prepare_llama2_7b.sh cat cat \
  --dump /path/to/.../0096-aten::cat \
  --site r1_L0_0096-aten__cat \
  --part 0 --base 0 --m 128 --total 2294

# rotary 里的 mul
bash 3_tool/tvgen/scripts/llama2_7b_data_prepare/prepare_llama2_7b.sh rotary mul \
  --site 03_rotary_0073

# act_fn 里的 mul；以后要抽 silu 再加 act_fn/silu/
bash 3_tool/tvgen/scripts/llama2_7b_data_prepare/prepare_llama2_7b.sh act_fn mul \
  --site 13_act_fn

# 按 layer0 site 名自动推断
bash 3_tool/tvgen/scripts/llama2_7b_data_prepare/prepare_llama2_7b.sh site 03_rotary_0073
```

准备完：

```bash
smsim -s aiacc_ms -t llama2_7b/cat/cat/<site>/p00 -vcs -immed
```
