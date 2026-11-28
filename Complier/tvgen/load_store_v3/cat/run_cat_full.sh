#!/usr/bin/env bash
# Sweep Llama2-7B real aten::cat sites through smtools (skip degenerate).
# Usage: bash run_cat_full.sh
# Env: M_PREFILL (default 128), M_DECODE (default 2), MAX_SITES (optional limit)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LSU_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
TVGEN_DIR="$(cd "${LSU_DIR}/.." && pwd)"
WKSP="$(cd "${TVGEN_DIR}/../.." && pwd)"
TB_DIR="${WKSP}/2_verification/aiacc/testbench"
SIM_ROOT="${TB_DIR}/sim"
LIST="$SCRIPT_DIR/lists/cat_real_sites.txt"
LOGDIR="${SIM_ROOT}/llama2_7b/cat/_full_sweep"
SUMMARY="${LOGDIR}/summary.tsv"
MASTER="${LOGDIR}/full_run.log"
PREPARE="${TVGEN_DIR}/scripts/llama2_7b_data_prepare/cat/cat/prepare_site.sh"
NUM_SMC=8
M_PREFILL="${M_PREFILL:-128}"
M_DECODE="${M_DECODE:-2}"
MAX_SITES="${MAX_SITES:-0}"

mkdir -p "$LOGDIR" "${SIM_ROOT}/lists"
GEN_CAT="${TVGEN_DIR}/scripts/llama2_7b_data_prepare/out/gen_cat_lsu_case"
# shellcheck disable=SC1090
source "${TB_DIR}/scripts/smsim/env_smtools.sh"

if [[ ! -f "${TB_DIR}/build/vcs/aiacc_ms/PASSED" ]]; then
  echo "[full] smbuild aiacc_ms (missing PASSED)"
  (cd "$TB_DIR" && smbuild -s aiacc_ms -vcs -immed -rm_prev_results)
fi

[[ -f "$LIST" ]] || { echo "missing $LIST"; exit 2; }
[[ -x "$GEN_CAT" ]] || FORCE_REBUILD_GEN=1 bash "$PREPARE" \
  "$(head -1 "$LIST")" 0 0 2 2 _warmup_build || true

{
  echo "========================================"
  echo "CAT full sweep @ $(date '+%F %T')"
  echo "M_PREFILL=$M_PREFILL M_DECODE=$M_DECODE MAX_SITES=${MAX_SITES:-all}"
  echo "list=$LIST"
  echo "========================================"
} | tee -a "$MASTER"

echo -e "site_tag\tround\tT\tparts\tpart_pass\tpart_fail\ttile_pass\ttile_fail\toverall" >"$SUMMARY"

find_result_summary() {
  local case_name="$1"
  local hit
  hit="$(find "$SIM_ROOT" -type f -path "*${case_name}*/verification_summary.log" 2>/dev/null | head -1 || true)"
  echo "$hit"
}

site_idx=0
overall_fail=0
while IFS= read -r DUMP; do
  [[ -n "$DUMP" ]] || continue
  site_idx=$((site_idx + 1))
  if [[ "$MAX_SITES" -gt 0 && "$site_idx" -gt "$MAX_SITES" ]]; then
    echo "[full] stop at MAX_SITES=$MAX_SITES" | tee -a "$MASTER"
    break
  fi

  round="r?"
  [[ "$DUMP" == *0000-round-1* ]] && round=r1
  [[ "$DUMP" == *0000-round-2* ]] && round=r2
  layer="$(echo "$DUMP" | sed -n 's|.*/\([0-9]*\)-\([0-9]*\)/.*self_attn.*|\2|p' | head -1)"
  catid="$(basename "$DUMP" | tr ':' '_')"
  TAG="${round}_L${layer}_${catid}"

  if ls "$DUMP"/00000-1147x* >/dev/null 2>&1; then
    T=1147; M="$M_PREFILL"
  else
    T=1; M="$M_DECODE"
  fi
  TOTAL=$((T * 2))
  SPAN=$((NUM_SMC * M))
  PARTS=$(( (TOTAL + SPAN - 1) / SPAN ))

  echo "===== SITE $site_idx $TAG T=$T TOTAL=$TOTAL M=$M PARTS=$PARTS =====" | tee -a "$MASTER"
  echo "[START] $TAG $(date '+%F %T')" | tee -a "$MASTER"

  LIST_REL="lists/llama2_7b_cat_cat_${TAG}.list"
  LIST_ABS="${SIM_ROOT}/${LIST_REL}"

  pp=0; pf=0; tp=0; tf=0
  for ((p = 0; p < PARTS; p++)); do
    BASE=$((p * SPAN))
    set +e
    bash "$PREPARE" "$DUMP" "$p" "$BASE" "$M" "$TOTAL" "$TAG" >>"$MASTER" 2>&1
    prc=$?
    set -e
    if [[ $prc -ne 0 ]]; then
      echo "[PREP FAIL] $TAG p$p rc=$prc" | tee -a "$MASTER"
      pf=$((pf + 1))
      overall_fail=1
      continue
    fi
  done

  # Canonical list (prepare also writes one; rewrite once for full site).
  {
    echo "# cat ${TAG} T=${T} M=${M} TOTAL=${TOTAL} PARTS=${PARTS}"
    for ((p = 0; p < PARTS; p++)); do
      echo "llama2_7b/cat/cat/${TAG}/p$(printf '%02d' "$p")"
    done
  } >"$LIST_ABS"

  # One smregress for the site (each case gets post/verify independently).
  RESULT_SET="cat_${TAG}"
  echo "[run] smregress $LIST_REL rs=$RESULT_SET" | tee -a "$MASTER"
  set +e
  (
    cd "$SIM_ROOT"
    smregress -s aiacc_ms \
      -l "$LIST_REL" \
      -rs "$RESULT_SET" \
      -simonly -immed -rm_prev_results -nocleanup
  ) >>"$MASTER" 2>&1
  rrc=$?
  set -e

  for ((p = 0; p < PARTS; p++)); do
    CASE_NAME="llama2_7b/cat/cat/${TAG}/p$(printf '%02d' "$p")"
    SUM="$(find_result_summary "$CASE_NAME")"
    SITE_ROOT="${SIM_ROOT}/llama2_7b/cat/cat/${TAG}"
    mkdir -p "$SITE_ROOT"
    if [[ -n "$SUM" && -f "$SUM" ]]; then
      cp -f "$SUM" "${SITE_ROOT}/p$(printf '%02d' "$p")_verification_summary.log"
      if grep -q 'OVERALL=PASS' "$SUM"; then
        pp=$((pp + 1))
      else
        pf=$((pf + 1))
        overall_fail=1
      fi
    else
      pf=$((pf + 1))
      overall_fail=1
    fi
    TLOG="$(dirname "${SUM:-/tmp}")/llama_tile_log.txt"
    if [[ -f "$TLOG" ]]; then
      tp=$((tp + $(grep -c ' PASS$' "$TLOG" || true)))
      tf=$((tf + $(grep -c ' FAIL$' "$TLOG" || true)))
    fi
  done

  if [[ $pf -eq 0 && $rrc -eq 0 ]]; then ov=PASS; else ov=FAIL; overall_fail=1; fi
  echo -e "${TAG}\t${round}\t${T}\t${PARTS}\t${pp}\t${pf}\t${tp}\t${tf}\t${ov}" | tee -a "$SUMMARY"
  echo "[DONE ] $TAG overall=$ov parts_pass=$pp fail=$pf tiles=$tp/$tf $(date '+%F %T')" | tee -a "$MASTER"
done <"$LIST"

echo "[ALL  ] finished overall_fail=$overall_fail $(date '+%F %T')" | tee -a "$MASTER"
column -t -s $'\t' "$SUMMARY" | tee "${LOGDIR}/summary_pretty.txt" || true
exit "$overall_fail"
