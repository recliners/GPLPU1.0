#!/usr/bin/env bash
# sigmoid compute-only RTL 测试 (8 SMC, 跳过 LDB/STB)
#
# 用法:
#   ./run_sigmoid_compute_only.sh [elements] [seed] [--no-rebuild]
#     elements  总 fp16 元素数, 均分 8 SMC (默认 1000)
#     seed      随机种子 (默认 42)
#
# 内部会: 1) 调 gen_sigmoid_lsu_case 生成完整 L-C-S case 到 sim/sigmoid/_lcs_tmp (取 stage_1 IQ)
#         2) 重组为 sigmoid/compute_only: 只有 stage_0 (compute), 手工预灌 UR
#         3) source env_smtools.sh + 跑 smsim
#         4) 比对 bank3 dump vs host 黄金
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WKSP="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
TB_DIR="${WKSP}/2_verification/aiacc/testbench"
ENV_SH="${TB_DIR}/scripts/smsim/env_smtools.sh"
TVGEN_DIR="${WKSP}/3_tool/tvgen"

ELEMENTS="${1:-1000}"
SEED="${2:-42}"

[[ -f "$ENV_SH" ]] && source "$ENV_SH"

# 如果 gen binary 不存在, 先用 load_store_v3 的 run_rtl_test_v3.sh 构建一次 (不带 --run)
GEN_BIN="${TVGEN_DIR}/load_store_v3/out/gen_sigmoid_lsu_case"
if [[ ! -x "$GEN_BIN" ]]; then
    echo "[build] gen_sigmoid_lsu_case binary not found; running full L-C-S once to build it"
    "${TVGEN_DIR}/load_store_v3/run_rtl_test_v3.sh" sigmoid --seed "$SEED" || true
fi

PY="python3.12"; command -v "$PY" >/dev/null || PY="python3.8"; command -v "$PY" >/dev/null || PY="python3"
exec "$PY" "${SCRIPT_DIR}/run_sigmoid_compute_only.py" \
    --elements "$ELEMENTS" \
    --seed "$SEED" \
    --run --verify
