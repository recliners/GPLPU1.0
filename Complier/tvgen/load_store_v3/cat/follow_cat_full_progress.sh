#!/usr/bin/env bash
# Follow cat full sweep: append [PROG] stage lines to sim/llama2_7b/cat/_full_sweep/full_run.log
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WKSP="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
SIM_ROOT="${WKSP}/2_verification/aiacc/testbench/sim"
LOGDIR="${SIM_ROOT}/llama2_7b/cat/_full_sweep"
LOG="${LOGDIR}/full_run.log"
STAGE_EVERY="${STAGE_EVERY:-20}"
HEARTBEAT_SEC="${HEARTBEAT_SEC:-60}"

mkdir -p "$LOGDIR"

batch_pid="${1:-}"
if [[ -z "$batch_pid" ]]; then
  batch_pid="$(pgrep -f 'load_store_v3/cat/run_cat_full.sh' | head -1 || true)"
fi
[[ -n "$batch_pid" ]] || { echo "no run_cat_full.sh"; exit 1; }

last_key=""; last_emit=0; last_stage_num=-999999
echo "[PROG ] follow batch_pid=$batch_pid $(date '+%F %T')" | tee -a "$LOG"

while kill -0 "$batch_pid" 2>/dev/null; do
  # Match paths like llama2_7b/cat/cat/<site>/p00
  live="$(ps -eo args= 2>/dev/null | rg -o 'llama2_7b/cat/cat/[^[:space:]]+/p[0-9]+' | tail -1 || true)"
  part="$live"
  [[ -z "$part" ]] && { sleep 5; continue; }
  case_dir="${SIM_ROOT}/${part}"
  simlog="$(find "$case_dir" -name simulator.log 2>/dev/null | head -1 || true)"
  stage="?"; stage_num=-1
  if [[ -n "$simlog" && -f "$simlog" ]]; then
    hit="$(rg -o 'stage_[0-9]+/[0-9]+' "$simlog" 2>/dev/null | tail -1 || true)"
    if [[ -n "$hit" ]]; then
      stage="$hit"
      stage_num="${hit#stage_}"; stage_num="${stage_num%%/*}"
    fi
  fi
  now="$(date +%s)"; key="${part}|${stage}"; should=0
  if [[ "$key" != "$last_key" ]]; then
    if [[ "$stage_num" -ge 0 && $((stage_num - last_stage_num)) -ge "$STAGE_EVERY" ]]; then should=1
    elif [[ "$part" != "${last_key%%|*}" ]]; then should=1; fi
  fi
  if [[ $should -eq 0 && $((now - last_emit)) -ge "$HEARTBEAT_SEC" && "$stage" != "?" ]]; then should=1; fi
  if [[ $should -eq 1 ]]; then
    echo "[PROG ] $part ${stage} $(date '+%F %T')" | tee -a "$LOG"
    last_key="$key"; last_emit="$now"
    [[ "$stage_num" -ge 0 ]] && last_stage_num="$stage_num"
  fi
  sleep 5
done
echo "[PROG ] follow end $(date '+%F %T')" | tee -a "$LOG"
