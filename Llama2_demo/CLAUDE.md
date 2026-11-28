# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Llama2-7B w4f16 operator bring-up on an AIACC U280 FPGA card. The model is AWQ-quantized (group=128, asymmetric `w=(q-z)*s`); each operator is a fixed-shape computation delivered as an IQ file (sequence of 128-bit micro-instructions) that reads inputs from HBM, computes on-chip, and writes outputs back to HBM. This repo holds the operator registry, numpy golden references, and the on-board comparison test flow.

## Commands

Run from the repo root (no package structure; the test entrypoint patches `sys.path` itself). Python 3.10+, deps: `numpy`, `pytest`.

```bash
python3 iq_map.py                          # delivery manifest: all entries + IQ file existence + structural self-check
python3 test/test_iq_board.py --host       # host-side golden self-check (no board needed)
python3 test/test_iq_board.py prefill --host   # one phase only
python3 test/test_iq_board.py --list       # list all cases
pytest test/test_iq_board.py -v            # golden self-check + byte-exact cross-check vs cases/*.npz (skips if npz missing)
python3 test/test_iq_board.py [phase] [case]   # on-board flow (needs U280 + driver implementation)
python3 llama2.py --model_path <safetensors ckpt dir>  # end-to-end chat demo (prefill/decode implemented; needs U280 + driver, safetensors + transformers)
```

## Architecture

- **`iq_map.py`** — the single source of truth. Every operator (prefill 16 + decode 16 + common 1, plus a demo entry `prefill/sample`) is registered as an `IQSpec` with input/output `TensorSpec`s (slot name, shape, dtype), owner, and `iqfile` path. `check_consistency()` self-checks the table (unique `(phase, case)`, phase/group agreement, known dtypes, no duplicate iqfile paths). `load_iq()`/`load_all_iq()` parse delivered hex files into hardware little-endian bytes on the spec's `iq` member. Adding an operator means adding an `IQSpec` here — the test suite derives everything else from it.
- **`test/operators.py`** — numpy golden reference per operator. Interface dtypes match the registry (f16 activations, logical uint4 carried in uint8 arrays, LM head outputs f32); internally everything accumulates in f32 and rounds back to f16 to mimic hardware write-back. AWQ dequant is `w=(q-z)*s` along K with group=128.
- **`test/test_iq_board.py`** — one file containing golden generation + board flow + pytest entry. The `RECIPES` table maps `(phase, case)` → (golden seed name, generator function); `test_recipe_registry_covers_iq_map` forces RECIPES to stay in sync with `iq_map` whenever a spec is added. Generator functions must consume the seeded RNG in exactly the same order as the golden `cases/*.npz` files were made (byte-exact cross-check in `test_golden_matches_npz`).
- **`u280.py`** — board driver interface (`U280` class), currently a stub (owner 周炜智). Default slot base addresses match requirements doc §1 (`in_addrs`/`out_addrs`). `adjust_addr` (rewriting HBM base addresses into a loaded IQ for reuse) is gated on unverified assumption R1.
- **`llama2.py`** — end-to-end inference flow: reads a safetensors AWQ checkpoint via `llm_read.LlmRead`, repacks AWQ GEMM layout to the hardware MatMul_NT layout (qweight/qzeros transpose + nibble repack per `pack_uint4` convention, scales transpose), and uploads weights to HBM with a 4KB-aligned bump allocator. `run_prefill`/`run_decode` are implemented and share `_forward_layer` (per-layer KV cache address lists, xa/xb ping-pong hidden state, scratch buffers checkpointed via `_alloc_scratch` and freed per layer/step); RMSNorm/RoPE run as their §5 decompositions. The interactive chat loop lives in `__main__`. Board bring-up is still blocked on the `U280` driver implementation and assumptions R1/Q-W4/Q-PAR.
- **`llm_read.py`** — safetensors checkpoint reader: indexes tensor keys across shard files, and also loads `config.json` (used for `rope_theta` and baked-in shape checks).
- **`docs/operator_requirements.md`** — the operator requirements tables (synced from the Feishu doc) that `iq_map.py` shapes/dtypes align with.
- **`IQ/`** — delivered IQ hex files; a spec's `iqfile` field points here. Empty `iqfile` = not delivered → board run auto-SKIPs (not a failure).

## Conventions

- **Naming chain**: `case` names have no phase prefix; the golden case name is `{phase}_{case}` (npz filename = the RECIPES seed name). Note two deliberate mismatches: `matmul_xv` ↔ `*_matmul_av`, `add_f16` ↔ `*_add_residual`.
- **Pass criterion**: only per-element error ≤ ±0.01 vs the numpy reference counts as CASE PASS; DONE=1 / interrupt / RTL_VERSION are not evidence of passing.
- **Constant-folding principle (ADR-0002)**: shapes/indices/lengths are baked into IQ at generation time, never read from HBM at runtime; same-shape calls share one IQ; one execute submits ≤1024 128-bit IQs.
- **IQ hex format**: one 16B row per line, high byte first; reversed to little-endian per row at load time (parsing validates hex only, row width not enforced).
- Unverified assumptions are marked `UNVERIFIED` in code and tracked in README §未验证假设 (R1: IQ address-rewrite reuse; R2: Gather indices as runtime HBM data; R3: rsqrt magic LUT 128B layout extrapolated from the 64B OEM delivery; plus Q-W4/Q-PAR/Q-RMS/Q-ROPE).
