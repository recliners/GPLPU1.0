#!/usr/bin/env bash
# Llama op: lnorm / primitive: rsqrt (scalar_loop)
# Usage: prepare_site.sh --site 01_rsqrt_in|11_rsqrt_post [--part N]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/../../common.sh"
llama2_prepare_init_paths

LLAMA_OP=lnorm
PRIM=rsqrt
SEED=12345
NUM_SMC=8
K=64
TOTAL=4588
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

GEN="${OUT_DIR}/gen_lnorm_rsqrt_scalar_loop_lsu_case"
OP_LSU="${LSU_DIR}/lnorm_rsqrt_scalar_loop"
BCAST_LSU="${LSU_DIR}/lnorm_rsqrt_bcast"
SITE_ROOT="$(llama2_site_root "$LLAMA_OP" "$PRIM" "$SITE")"
LIST_REL="$(llama2_list_rel "$LLAMA_OP" "$PRIM" "$SITE")"
SPAN=$((K * NUM_SMC))
NSIM="$(llama2_nsim "$TOTAL" "$SPAN")"

mkdir -p "$SITE_ROOT" "${SIM_ROOT}/llama2_7b/${LLAMA_OP}/${PRIM}/${SITE}"
: >"${SITE_ROOT}/prepare.log"
log() { echo "$@" | tee -a "${SITE_ROOT}/prepare.log"; }

if [[ ! -x "$GEN" || "${FORCE_REBUILD_GEN:-0}" == "1" ]]; then
  log "[prepare] build $(basename "$GEN")"
  llama2_build_gen \
    "${OP_LSU}/gen_lnorm_rsqrt_scalar_loop_lsu_case.cpp" \
    "${OP_LSU}/lnorm_rsqrt_scalar_loop_lsu_op.cpp" \
    "${BCAST_LSU}/lnorm_rsqrt_bcast_lsu_op.cpp" \
    "$GEN"
fi

generate_one() {
  local part="$1"
  local base=$((part * SPAN))
  local case_rel case_abs hbm_dir
  case_rel="$(llama2_case_rel "$LLAMA_OP" "$PRIM" "$SITE" "$part")"
  case_abs="${SIM_ROOT}/${case_rel}"
  hbm_dir="${case_abs}/hbm_init"
  rm -rf "$case_abs"; mkdir -p "$hbm_dir"
  log "[prepare lnorm/rsqrt] ${case_rel}: base=${base}"

  LNORM_BCAST_SELF_BIN="${INPUTS}/self.bin" \
  LNORM_BCAST_OTHER_BIN="${INPUTS}/other.bin" \
  LNORM_BCAST_BASE_TILE="$base" \
  LNORM_BCAST_TILES_PER_SIM="$K" \
    "$GEN" "$case_abs" "$hbm_dir" "$SEED" >>"${SITE_ROOT}/prepare.log" 2>&1

  llama2_write_verify_env "$case_abs" \
    "LLAMA_VERIFY_TYPE=lnorm" \
    "LLAMA_OP=$LLAMA_OP" "LLAMA_PRIM=$PRIM" \
    "LLAMA_SITE=$SITE" "LLAMA_KIND=lnorm_rsqrt_scalar_loop" \
    "LLAMA_BASE=$base" "LLAMA_K=$K" "LLAMA_NUM_SMC=$NUM_SMC" \
    "LLAMA_TOTAL_TILES=$TOTAL" \
    "LLAMA_RETURN_BIN=${INPUTS}/return.bin" \
    "LLAMA_SIM_INDEX=$((part + 1))"
}

if [[ -n "$PART" ]]; then
  generate_one "$PART"
  llama2_write_list "$LLAMA_OP" "$PRIM" "$SITE" "$PART" "# lnorm/rsqrt ${SITE}" >/dev/null
  last="$PART"
else
  for ((i = 0; i < NSIM; ++i)); do generate_one "$i"; done
  llama2_write_list "$LLAMA_OP" "$PRIM" "$SITE" "$((NSIM - 1))" "# lnorm/rsqrt ${SITE}" >/dev/null
  last=$((NSIM - 1))
fi

llama2_write_site_meta "$SITE_ROOT" \
  "SITE=$SITE" "LLAMA_OP=$LLAMA_OP" "PRIM=$PRIM" "KIND=lnorm_rsqrt_scalar_loop" \
  "CASE_PREFIX=llama2_7b/${LLAMA_OP}/${PRIM}/${SITE}" \
  "LIST=${LIST_REL}" "NSIM=$NSIM" "LAST_PART=$last" "SITE_ROOT=$SITE_ROOT"

log "[prepare lnorm/rsqrt] done site=$SITE nsim=$NSIM list=$LIST_REL"
echo "$LIST_REL"
