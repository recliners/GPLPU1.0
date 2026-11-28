#!/usr/bin/env bash
# Llama op: cat / primitive: cat
# Usage:
#   prepare_site.sh --dump DIR --site TAG --part N --base TILE --m M --total N
#   prepare_site.sh DUMP PART BASE M TOTAL [SITE]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/../../common.sh"
llama2_prepare_init_paths

LLAMA_OP=cat
PRIM=cat
SEED=20260715
NUM_SMC=8
DUMP="" SITE="" PART="" BASE="" M="" TOTAL=""

usage() {
  cat <<'EOF'
Usage:
  prepare_site.sh --dump DIR --site TAG --part N --base TILE --m M --total N
  prepare_site.sh DUMP PART BASE M TOTAL [SITE]
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dump) DUMP="$2"; shift 2 ;;
    --site) SITE="$2"; shift 2 ;;
    --part) PART="$2"; shift 2 ;;
    --base) BASE="$2"; shift 2 ;;
    --m|--M) M="$2"; shift 2 ;;
    --total) TOTAL="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --*) echo "unknown option: $1" >&2; usage; exit 2 ;;
    *) break ;;
  esac
done

if [[ $# -ge 5 ]]; then
  DUMP="${DUMP:-$1}"; PART="${PART:-$2}"; BASE="${BASE:-$3}"
  M="${M:-$4}"; TOTAL="${TOTAL:-$5}"; SITE="${SITE:-${6:-site}}"
elif [[ -z "$DUMP" || -z "$SITE" || -z "$PART" || -z "$BASE" || -z "$M" || -z "$TOTAL" ]]; then
  usage; exit 2
fi

[[ -d "$DUMP" ]] || { echo "missing dump: $DUMP"; exit 2; }

GEN="${OUT_DIR}/gen_cat_lsu_case"
CAT_LSU="${LSU_DIR}/cat"
PRODUCT_ROOT="$(llama2_product_root "$LLAMA_OP" "$PRIM" "$SITE")"
CASE_REL="$(llama2_case_rel "$LLAMA_OP" "$PRIM" "$SITE" "$PART")"
CASE_ABS="${SIM_ROOT}/${CASE_REL}"
HBM_DIR="${CASE_ABS}/hbm_init"
LIST_REL="$(llama2_list_rel "$LLAMA_OP" "$PRIM" "$SITE")"

mkdir -p "$PRODUCT_ROOT" "${SIM_ROOT}/llama2_7b/${LLAMA_OP}/${PRIM}/${SITE}" "$HBM_DIR"
llama2_ensure_gen "$GEN" "${CAT_LSU}/gen_cat_lsu_case.cpp" "${CAT_LSU}/cat_lsu_op.cpp"

rm -rf "$CASE_ABS"
mkdir -p "$CASE_ABS" "$HBM_DIR"

export CAT_DUMP_DIR="$DUMP" CAT_TILES_PER_SIM="$M" CAT_BASE_TILE="$BASE" CAT_TOTAL_TILES="$TOTAL"
echo "[prepare cat/cat] $CASE_REL dump=$DUMP base=$BASE M=$M total=$TOTAL"
"$GEN" "$CASE_ABS" "$HBM_DIR" "$SEED"
: >"${CASE_ABS}/tile_stage_stride_2"

RET="$(ls "$DUMP"/00002-*return.bin | head -1)"
llama2_write_verify_env "$CASE_ABS" \
  "LLAMA_VERIFY_TYPE=cat" \
  "LLAMA_OP=$LLAMA_OP" "LLAMA_PRIM=$PRIM" \
  "LLAMA_SITE=$SITE" "LLAMA_KIND=cat" \
  "LLAMA_BASE=$BASE" "LLAMA_K=$M" "LLAMA_NUM_SMC=$NUM_SMC" \
  "LLAMA_TOTAL_TILES=$TOTAL" "LLAMA_RETURN_BIN=$RET" \
  "LLAMA_SIM_INDEX=$((PART + 1))"

llama2_write_list "$LLAMA_OP" "$PRIM" "$SITE" "$PART" \
  "# cat/cat ${SITE} M=${M} TOTAL=${TOTAL}" >/dev/null

llama2_write_site_meta "$PRODUCT_ROOT" \
  "SITE=$SITE" "LLAMA_OP=$LLAMA_OP" "PRIM=$PRIM" "KIND=cat" \
  "CASE_PREFIX=llama2_7b/${LLAMA_OP}/${PRIM}/${SITE}" \
  "LIST=${LIST_REL}" "CASE=${CASE_REL}" \
  "PART=$PART" "BASE=$BASE" "M=$M" "TOTAL=$TOTAL" \
  "DUMP=$DUMP" "PRODUCT_ROOT=$PRODUCT_ROOT"

echo "[prepare cat/cat] done case=$CASE_ABS list=$LIST_REL"
