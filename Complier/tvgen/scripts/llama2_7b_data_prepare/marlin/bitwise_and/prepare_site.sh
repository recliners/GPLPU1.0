#!/usr/bin/env bash
# Llama op: marlin / primitive: bitwise_and.Scalar
# Software prepares div.Scalar(x, 16) as uint32 >> 4; RTL computes & 0xF.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/../../common.sh"
llama2_prepare_init_paths

LLAMA_OP=marlin
PRIM=bitwise_and
SITE="r1r2_L27_qkv_zeros_shift4_maskf"
SEED=20260727
NUM_SMC=8
WORDS_PER_SMC=255
TOTAL_WORDS=$((64 * 1536 * 4 / 16))
SHIFT=4
MASK=0xF
PART=""
SOURCE_BIN="/home/bupt/0000-round-1/0047-forward/2558-27/2569-self_attn/2569-qkv_proj/2570-_C::marlin_gemm/00003-64x1536xint32-b_zeros_or_none.bin"
ROUND2_SOURCE="/home/bupt/0000-round-2/0037-forward/2548-27/2559-self_attn/2559-qkv_proj/2560-_C::marlin_gemm/00003-64x1536xint32-b_zeros_or_none.bin"

usage() {
  echo "Usage: prepare_site.sh [--site SITE] [--source BIN] [--part N]"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --site) SITE="$2"; shift 2 ;;
    --source) SOURCE_BIN="$2"; shift 2 ;;
    --part) PART="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --*) echo "unknown option: $1" >&2; usage; exit 2 ;;
    *) echo "unexpected argument: $1" >&2; usage; exit 2 ;;
  esac
done

[[ -f "$SOURCE_BIN" ]] || { echo "缺少 packed Llama 数据: $SOURCE_BIN" >&2; exit 2; }
if [[ -f "$ROUND2_SOURCE" ]]; then
  source_sha="$(sha256sum "$SOURCE_BIN" | awk '{print $1}')"
  round2_sha="$(sha256sum "$ROUND2_SOURCE" | awk '{print $1}')"
  [[ "$source_sha" == "$round2_sha" ]] || {
    echo "round-1/round-2 packed zero-point 不同，不能合并为一个 site" >&2
    exit 2
  }
else
  source_sha="$(sha256sum "$SOURCE_BIN" | awk '{print $1}')"
  round2_sha="MISSING"
fi

GEN="${OUT_DIR}/gen_bitwise_and_lsu_case"
BW_LSU="${LSU_DIR}/bitwise_and"
OVERLAY="${BW_LSU}/overlay_llama_scalar_case.py"
SITE_ROOT="$(llama2_site_root "$LLAMA_OP" "$PRIM" "$SITE")"
LIST_REL="$(llama2_list_rel "$LLAMA_OP" "$PRIM" "$SITE")"
SPAN=$((WORDS_PER_SMC * NUM_SMC))
NSIM="$(llama2_nsim "$TOTAL_WORDS" "$SPAN")"

mkdir -p "$SITE_ROOT"
: >"${SITE_ROOT}/prepare.log"
log() { echo "$@" | tee -a "${SITE_ROOT}/prepare.log"; }

llama2_ensure_gen "$GEN" \
  "${BW_LSU}/gen_bw_and_lsu_case.cpp" \
  "${BW_LSU}/bw_and_lsu_op.cpp"

generate_one() {
  local part="$1"
  local base_word=$((part * SPAN))
  local case_rel case_abs hbm_dir
  case_rel="$(llama2_case_rel "$LLAMA_OP" "$PRIM" "$SITE" "$part")"
  case_abs="${SIM_ROOT}/${case_rel}"
  hbm_dir="${case_abs}/hbm_init"
  rm -rf "$case_abs"
  mkdir -p "$hbm_dir"
  log "[prepare marlin/bitwise_and] ${case_rel}: base_word=${base_word}"

  LSU_WC="$WORDS_PER_SMC" \
    "$GEN" "$case_abs" "$hbm_dir" "$SEED" >>"${SITE_ROOT}/prepare.log" 2>&1

  python3 "$OVERLAY" \
    --packed "$SOURCE_BIN" \
    --case "$case_abs" \
    --base-word "$base_word" \
    --words-per-smc "$WORDS_PER_SMC" \
    --num-smc "$NUM_SMC" \
    --shift "$SHIFT" \
    --mask "$MASK" >>"${SITE_ROOT}/prepare.log" 2>&1
}

if [[ -n "$PART" ]]; then
  [[ "$PART" -ge 0 && "$PART" -lt "$NSIM" ]] || {
    echo "part out of range: $PART (nsim=$NSIM)" >&2
    exit 2
  }
  generate_one "$PART"
  llama2_write_list "$LLAMA_OP" "$PRIM" "$SITE" "$PART" \
    "# marlin/bitwise_and.Scalar ${SITE}" >/dev/null
  last="$PART"
else
  for ((i = 0; i < NSIM; ++i)); do
    generate_one "$i"
  done
  llama2_write_list "$LLAMA_OP" "$PRIM" "$SITE" "$((NSIM - 1))" \
    "# marlin/bitwise_and.Scalar ${SITE}" >/dev/null
  last=$((NSIM - 1))
fi

llama2_write_site_meta "$SITE_ROOT" \
  "SITE=$SITE" "LLAMA_OP=$LLAMA_OP" "PRIM=$PRIM" \
  "KIND=bitwise_and.Scalar" \
  "CASE_PREFIX=llama2_7b/${LLAMA_OP}/${PRIM}/${SITE}" \
  "LIST=${LIST_REL}" "NSIM=$NSIM" \
  "WORDS_PER_SMC=$WORDS_PER_SMC" "NUM_SMC=$NUM_SMC" \
  "TOTAL_WORDS=$TOTAL_WORDS" "SPAN=$SPAN" "LAST_PART=$last" \
  "SOURCE_BIN=$SOURCE_BIN" "SOURCE_SHA256=$source_sha" \
  "ROUND2_SOURCE=$ROUND2_SOURCE" "ROUND2_SHA256=$round2_sha" \
  "SOFTWARE_PREPROCESS=uint32_shift_right_${SHIFT}" \
  "RTL_OPERATION=bitwise_and_scalar_${MASK}" \
  "SITE_ROOT=$SITE_ROOT"

log "[prepare marlin/bitwise_and] done site=$SITE nsim=$NSIM list=$LIST_REL"
echo "$LIST_REL"
