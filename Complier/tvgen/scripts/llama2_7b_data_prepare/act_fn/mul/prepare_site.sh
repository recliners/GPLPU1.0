#!/usr/bin/env bash
# Llama op: act_fn / primitive: mul (SiluAndMul 中的 aten::mul)
# Usage: prepare_site.sh --site 13_act_fn [--part N]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/../../common.sh"
llama2_prepare_init_paths

LLAMA_OP=act_fn
PRIM=mul
SEED=12345
NUM_SMC=8
K=64
TOTAL=6166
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

GEN="${OUT_DIR}/gen_act_fn_lsu_case"
OP_LSU="${LSU_DIR}/act_fn"
SITE_ROOT="$(llama2_site_root "$LLAMA_OP" "$PRIM" "$SITE")"
LIST_REL="$(llama2_list_rel "$LLAMA_OP" "$PRIM" "$SITE")"
SPAN=$((K * NUM_SMC))
NSIM="$(llama2_nsim "$TOTAL" "$SPAN")"

mkdir -p "$SITE_ROOT" "${SIM_ROOT}/llama2_7b/${LLAMA_OP}/${PRIM}/${SITE}"
: >"${SITE_ROOT}/prepare.log"
log() { echo "$@" | tee -a "${SITE_ROOT}/prepare.log"; }

llama2_ensure_gen "$GEN" \
  "${OP_LSU}/gen_act_fn_lsu_case.cpp" \
  "${OP_LSU}/act_fn_lsu_op.cpp"

generate_one() {
  local part="$1"
  local base=$((part * SPAN))
  local case_rel case_abs hbm_dir
  case_rel="$(llama2_case_rel "$LLAMA_OP" "$PRIM" "$SITE" "$part")"
  case_abs="${SIM_ROOT}/${case_rel}"
  hbm_dir="${case_abs}/hbm_init"
  rm -rf "$case_abs"; mkdir -p "$hbm_dir"
  log "[prepare act_fn/mul] ${case_rel}: base=${base}"

  ACTFN_SELF_BIN="${INPUTS}/self.bin" \
  ACTFN_OTHER_BIN="${INPUTS}/other.bin" \
  ACTFN_BASE_TILE="$base" \
  ACTFN_TILES_PER_SIM="$K" \
    "$GEN" "$case_abs" "$hbm_dir" "$SEED" >>"${SITE_ROOT}/prepare.log" 2>&1

  llama2_write_verify_env "$case_abs" \
    "LLAMA_VERIFY_TYPE=actfn" \
    "LLAMA_OP=$LLAMA_OP" "LLAMA_PRIM=$PRIM" \
    "LLAMA_SITE=$SITE" "LLAMA_KIND=act_fn" \
    "LLAMA_BASE=$base" "LLAMA_K=$K" "LLAMA_NUM_SMC=$NUM_SMC" \
    "LLAMA_TOTAL_TILES=$TOTAL" \
    "LLAMA_RETURN_BIN=${INPUTS}/return.bin" \
    "LLAMA_SIM_INDEX=$((part + 1))" \
    "LLAMA_TOTAL_ELEMS=12626176"
}

if [[ -n "$PART" ]]; then
  generate_one "$PART"
  llama2_write_list "$LLAMA_OP" "$PRIM" "$SITE" "$PART" "# act_fn/mul ${SITE}" >/dev/null
  last="$PART"
else
  for ((i = 0; i < NSIM; ++i)); do generate_one "$i"; done
  llama2_write_list "$LLAMA_OP" "$PRIM" "$SITE" "$((NSIM - 1))" "# act_fn/mul ${SITE}" >/dev/null
  last=$((NSIM - 1))
fi

llama2_write_site_meta "$SITE_ROOT" \
  "SITE=$SITE" "LLAMA_OP=$LLAMA_OP" "PRIM=$PRIM" "KIND=act_fn" \
  "CASE_PREFIX=llama2_7b/${LLAMA_OP}/${PRIM}/${SITE}" \
  "LIST=${LIST_REL}" "NSIM=$NSIM" "LAST_PART=$last" "SITE_ROOT=$SITE_ROOT"

log "[prepare act_fn/mul] done site=$SITE nsim=$NSIM list=$LIST_REL"
echo "$LIST_REL"
