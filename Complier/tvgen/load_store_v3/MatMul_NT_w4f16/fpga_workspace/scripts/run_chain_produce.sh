#!/usr/bin/env bash
# run_chain_produce.sh — 链式 producer 专用：run_n_tiles + 每 tile 落 ordered dump。
# 与 run_n_tiles.sh 行为一致（换 bundle、跑 case、比 golden），唯一区别是每次把
# runner 的 --dump-ordered 输出存到 $DUMPS/tile_XXXX.bin（逻辑 [M][32] f16 LE）。
# 用法: ./run_chain_produce.sh <n_tiles> [start_tile] [dumps_dir]
set -uo pipefail
PKG=$(cd "$(dirname "$0")" && pwd)
TILES_ROOT=${TILES_ROOT:-$PKG/tiles}
N=${1:?usage: run_chain_produce.sh <n_tiles> [start_tile] [dumps_dir]}
START=${2:-0}
DUMPS=${3:-$PKG/dumps_ordered}
mkdir -p "$DUMPS"

pass=0; fail=0
for ((t=START; t<START+N; ++t)); do
  tb=$(printf "%s/tile_%04d" "$TILES_ROOT" "$t")
  if [[ ! -f "$tb/segments/segments.json" ]]; then
    echo "[tile $t] missing bundle: $tb" >&2
    exit 1
  fi
  rm -rf "$PKG/case/hbm_data"
  cp -aL "$tb/segments" "$PKG/case/hbm_data"
  for s in "$PKG"/case/smc_*; do rm -rf "$s/output_bank"; done
  cp -a "$tb/golden/." "$PKG/case/"
  cp "$tb/meta_v3.json" "$PKG/case/meta_v3.json"
  echo "===== tile $t begin ($(date +%H:%M:%S)) ====="
  if "$PKG/run_one_case.sh" --dump-ordered "$DUMPS/tile_$(printf %04d "$t").bin" \
        > "$PKG/logs_tile_$(printf %04d "$t").txt" 2>&1; then
    pass=$((pass+1)); echo "[tile $t] PASS (dump: $DUMPS/tile_$(printf %04d "$t").bin)"
  else
    fail=$((fail+1)); echo "[tile $t] FAIL (log: $PKG/logs_tile_$(printf %04d "$t").txt)"
  fi
done
echo "PRODUCE DONE pass=$pass fail=$fail range=[$START,$((START+N))) dumps=$DUMPS"
[ "$fail" -eq 0 ]
