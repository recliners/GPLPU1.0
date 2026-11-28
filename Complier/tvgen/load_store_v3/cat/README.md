# Cat L-S in aiacc_smtools_v2

Port of `/home/jabari/cat_ls_2stage_ws` into smtools. **Mul / rotary / act_fn / weight 默认行为不变。**

## Isolation guarantees

| Layer | Guard |
|-------|--------|
| `LsuOpBase::skip_compute_stage()` | default `false` → 现有 op 仍走 L-C-S 3 stage |
| TB `+TILE_STAGE_STRIDE` | **default 3**；不传 plusarg ≡ 原 `xi % 3` |
| smsim auto inject | 仅 `cat_*` case 名或 `tile_stage_stride_2` marker → `+TILE_STAGE_STRIDE=2` |
| prepare/run | `scripts/llama2_7b_data_prepare/cat/cat/`；旧脚本转发 |
| lists | `sim/lists/llama2_7b_cat_cat_<site>.list` |

## Files

- `cat_lsu_op.{h,cpp}` / `gen_cat_lsu_case.cpp` / `verify_cat_hbm.py`
- C++：`cat_lsu_op.{h,cpp}` / `gen_cat_lsu_case.cpp` / `verify_cat_hbm.py`
- Prepare：`scripts/llama2_7b_data_prepare/cat/cat/prepare_site.sh`（旧 `prepare_cat_part.sh` 转发）
- Run：`run_cat_part.sh` / `run_cat_full.sh`
- `lists/cat_real_sites.txt`（可选全量扫）

## Run (smtools)

```bash
# prepare only
bash 3_tool/tvgen/scripts/llama2_7b_data_prepare/prepare_llama2_7b.sh cat cat \
  --dump /home/bupt/.../0265-aten::cat \
  --site r1_L0_0265-aten__cat \
  --part 0 --base 0 --m 128 --total 2294

# prepare + smregress
bash 3_tool/tvgen/load_store_v3/cat/run_cat_part.sh \
  /home/bupt/0000-round-1/0047-forward/0233-2/0244-self_attn/0248-rotary_emb/0265-aten::cat \
  0 0 128 2294 r1_L0_0265-aten__cat
```

首次需重编 `aiacc_ms` simv（TB 加了可选 plusarg）。未传 plusarg 的旧用例仍 stride=3。
