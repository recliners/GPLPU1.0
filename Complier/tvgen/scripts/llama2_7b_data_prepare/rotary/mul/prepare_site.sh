#!/usr/bin/env bash
# Llama op: rotary / primitive: mul (RoPE aten::mul)
# Usage: prepare_site.sh --site 03_rotary_0073 [--part N]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/../../common.sh"
llama2_prepare_init_paths

LLAMA_OP=rotary
PRIM=mul
SEED=12345
NUM_SMC=8
K=64
TOTAL=1147
SITE="" PART=""

usage() { echo "Usage: prepare_site.sh --site SITE [--part N]"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --site) SITE="$2"; shift 2 ;;
    --part) PART="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --*) echo "unknown option: $1" >&2; usage; exit 2 ;;
    *) SITE="${SITE:-$1}"; shift; break ;;
  esac
done

SITE="${SITE:?site required}"
INPUTS="${TVGEN_DIR}/op/mul/llama2_7b_layer0/${SITE}/inputs"
for file in self.bin other.bin return.bin; do
  [[ -f "${INPUTS}/${file}" ]] || { echo "缺少 Llama2 trace: ${INPUTS}/${file}"; exit 2; }
done

GEN="${OUT_DIR}/gen_rotary_lsu_case"
ROT_LSU="${LSU_DIR}/rotary"
SITE_ROOT="$(llama2_site_root "$LLAMA_OP" "$PRIM" "$SITE")"
LIST_REL="$(llama2_list_rel "$LLAMA_OP" "$PRIM" "$SITE")"
SPAN=$((K * NUM_SMC))
NSIM="$(llama2_nsim "$TOTAL" "$SPAN")"

mkdir -p "$SITE_ROOT" "${SIM_ROOT}/llama2_7b/${LLAMA_OP}/${PRIM}/${SITE}"
: >"${SITE_ROOT}/prepare.log"
log() { echo "$@" | tee -a "${SITE_ROOT}/prepare.log"; }

llama2_ensure_gen "$GEN" \
  "${ROT_LSU}/gen_rotary_lsu_case.cpp" \
  "${ROT_LSU}/rotary_lsu_op.cpp"

generate_one() {
  local part="$1"
  local base=$((part * SPAN))
  local case_rel case_abs hbm_dir
  case_rel="$(llama2_case_rel "$LLAMA_OP" "$PRIM" "$SITE" "$part")"
  case_abs="${SIM_ROOT}/${case_rel}"
  hbm_dir="${case_abs}/hbm_init"
  rm -rf "$case_abs"; mkdir -p "$hbm_dir"
  log "[prepare rotary/mul] ${case_rel}: base=${base} K=${K}"

  ROT_SELF_BIN="${INPUTS}/self.bin" \
  ROT_OTHER_BIN="${INPUTS}/other.bin" \
  ROT_BASE_TILE="$base" \
  ROT_TILES_PER_SIM="$K" \
    "$GEN" "$case_abs" "$hbm_dir" "$SEED" >>"${SITE_ROOT}/prepare.log" 2>&1

  llama2_write_verify_env "$case_abs" \
    "LLAMA_VERIFY_TYPE=rotary" \
    "LLAMA_OP=$LLAMA_OP" "LLAMA_PRIM=$PRIM" \
    "LLAMA_SITE=$SITE" "LLAMA_KIND=rotary" \
    "LLAMA_BASE=$base" "LLAMA_K=$K" "LLAMA_NUM_SMC=$NUM_SMC" \
    "LLAMA_TOTAL_TILES=$TOTAL" \
    "LLAMA_RETURN_BIN=${INPUTS}/return.bin" \
    "LLAMA_SIM_INDEX=$((part + 1))"
}

if [[ -n "$PART" ]]; then
  [[ "$PART" -ge 0 && "$PART" -lt "$NSIM" ]] || { echo "part out of range: $PART (nsim=$NSIM)"; exit 2; }
  generate_one "$PART"
  llama2_write_list "$LLAMA_OP" "$PRIM" "$SITE" "$PART" "# rotary/mul ${SITE}" >/dev/null
  last="$PART"
else
  for ((i = 0; i < NSIM; ++i)); do generate_one "$i"; done
  llama2_write_list "$LLAMA_OP" "$PRIM" "$SITE" "$((NSIM - 1))" "# rotary/mul ${SITE}" >/dev/null
  last=$((NSIM - 1))
fi

llama2_write_site_meta "$SITE_ROOT" \
  "SITE=$SITE" "LLAMA_OP=$LLAMA_OP" "PRIM=$PRIM" "KIND=rotary" \
  "CASE_PREFIX=llama2_7b/${LLAMA_OP}/${PRIM}/${SITE}" \
  "LIST=${LIST_REL}" "NSIM=$NSIM" "K=$K" "TOTAL=$TOTAL" "SPAN=$SPAN" \
  "LAST_PART=$last" "SITE_ROOT=$SITE_ROOT"

log "[prepare rotary/mul] done site=$SITE nsim=$NSIM list=$LIST_REL"
echo "$LIST_REL"
