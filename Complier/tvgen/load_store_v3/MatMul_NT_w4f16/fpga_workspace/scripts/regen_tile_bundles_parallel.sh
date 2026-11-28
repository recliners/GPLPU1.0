#!/usr/bin/env bash
# 修复 col_base bug 后全量重生成 944 个 tile bundle（8 路并发/形状，4 形状并发）。
# mk_tile_bundle.py 写前 rmtree 目标目录，直接覆盖旧 v1 布局 bundle。
set -uo pipefail
WK=/home/wenyang.zhang/aiacc/ipset/1_ip/GPLPU/v1.0/3_tool/tvgen/load_store_v3/MatMul_NT_w4f16/fpga_workspace
PY="$WK/scripts/mk_tile_bundle.py"
mkdir -p "$WK/logs"

gen_shape() { # $1=name $2=M $3=K $4=N $5=tdir $6=ntiles
  local name=$1 ntiles=$6
  echo "[regen] $name start ($ntiles tiles, $(date +%H:%M:%S))"
  seq 0 $((ntiles-1)) | xargs -P 8 -I{} sh -c \
    "python3 '$PY' '$1' '$2' '$3' '$4' '$5' {} >>'$WK/logs/regen_$1.log' 2>&1 || echo FAIL_{} >> '$WK/logs/regen_$1.fail'"
  local nfail=0
  [ -f "$WK/logs/regen_$1.fail" ] && nfail=$(wc -l < "$WK/logs/regen_$1.fail")
  echo "[regen] $name done, failures=$nfail ($(date +%H:%M:%S))"
  [ "$nfail" -eq 0 ]
}

rm -f "$WK"/logs/regen_*.fail
gen_shape gate_up_dec 1 4096 11008 m1_k4096_n11008 344 &
gen_shape down_dec   1 11008 4096 m1_k11008_n4096 128 &
gen_shape gate_up_pre 256 4096 11008 m256_k4096_n11008 344 &
gen_shape down_pre   256 11008 4096 m256_k11008_n4096 128 &
wait
echo ALL_REGEN_DONE
