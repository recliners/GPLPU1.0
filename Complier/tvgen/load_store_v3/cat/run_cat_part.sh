#!/usr/bin/env bash
# Run one prepared cat part via smtools smsim/smregress.
# Usage: run_cat_part.sh <dump_dir> <part> <base> <M> <total> [site_tag]
# Or with SKIP_PREPARE=1 after prepare_cat_part.sh already ran.
set -euo pipefail

DUMP="${1:?dump_dir}"
PART="${2:?part}"
BASE="${3:?base}"
M="${4:?M}"
TOTAL="${5:?total}"
TAG="${6:-site}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LSU_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
TVGEN_DIR="$(cd "${LSU_DIR}/.." && pwd)"
WKSP="$(cd "${TVGEN_DIR}/../.." && pwd)"
TB_DIR="${WKSP}/2_verification/aiacc/testbench"
SIM_ROOT="${TB_DIR}/sim"
SITE_ROOT="${SIM_ROOT}/llama2_7b/cat/cat/${TAG}"
PREPARE="${TVGEN_DIR}/scripts/llama2_7b_data_prepare/cat/cat/prepare_site.sh"
RESULT_SET="cat_${TAG}"

mkdir -p "$SITE_ROOT"
RUN_LOG="${SITE_ROOT}/run_p$(printf '%02d' "$PART").log"
: >"$RUN_LOG"
log() { echo "$@" | tee -a "$RUN_LOG"; }

if [[ "${SKIP_PREPARE:-0}" != "1" ]]; then
  log "[run_cat] prepare"
  bash "$PREPARE" "$DUMP" "$PART" "$BASE" "$M" "$TOTAL" "$TAG" | tee -a "$RUN_LOG"
fi

# shellcheck disable=SC1090
source "${SITE_ROOT}/site_meta.env"
LIST="$LIST"

# shellcheck disable=SC1090
source "${TB_DIR}/scripts/smsim/env_smtools.sh"

# TB change (+TILE_STAGE_STRIDE) requires rebuild once; mul stays default stride=3.
if [[ ! -f "${TB_DIR}/build/vcs/aiacc_ms/PASSED" || "${FORCE_SMBUILD:-0}" == "1" ]]; then
  log "[run_cat] smbuild aiacc_ms"
  (
    cd "$TB_DIR"
    smbuild -s aiacc_ms -vcs -immed -rm_prev_results
  ) 2>&1 | tee -a "$RUN_LOG"
fi

log "[run_cat] smregress list=$LIST rs=$RESULT_SET"
cd "$SIM_ROOT"
smregress -s aiacc_ms \
  -l "$LIST" \
  -rs "$RESULT_SET" \
  -simonly -immed -rm_prev_results -nocleanup \
  2>&1 | tee -a "$RUN_LOG"

CASE_LEAF="p$(printf '%02d' "$PART")"
CASE_REL="llama2_7b/cat/cat/${TAG}/${CASE_LEAF}"
RESULT_DIR="$(find "${SIM_ROOT}/${CASE_REL}" -type d -name '*.aiacc_ms*' 2>/dev/null | head -1 || true)"
if [[ -z "$RESULT_DIR" ]]; then
  RESULT_DIR="$(find "$SIM_ROOT" -type d -path "*/llama2_7b/cat/cat/${TAG}/${CASE_LEAF}/*.aiacc_ms*" 2>/dev/null | head -1 || true)"
fi

if [[ -n "$RESULT_DIR" && -f "${RESULT_DIR}/verification_summary.log" ]]; then
  SUMMARY="${RESULT_DIR}/verification_summary.log"
  cp -f "$SUMMARY" "${SITE_ROOT}/p$(printf '%02d' "$PART")_verification_summary.log"
  log "[run_cat] summary:"
  cat "$SUMMARY" | tee -a "$RUN_LOG"
  if grep -q 'OVERALL=PASS' "$SUMMARY"; then
    log "[run_cat] PASS"
    exit 0
  fi
  log "[run_cat] FAIL"
  exit 1
fi

log "[run_cat] warning: verification_summary.log not found; check smstatus"
smstatus -s aiacc_ms -l "$LIST" -rs "$RESULT_SET" 2>&1 | tee -a "$RUN_LOG" || true
exit 2
