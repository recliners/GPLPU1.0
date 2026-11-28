#!/bin/bash
# sweep_a1_channel.sh — MatMul_f16 A1（64 列/tile）全量 N=32000 channel 布局扫描
# 500 tile = 33×15 + 1×5，每次仿真最多 15 tile（per_tile=66816B，TB 通道 1MiB 上限）。
# 用法（必须先 cd ipset 根 && source bootenv）：
#   cd 1_ip/GPLPU/v1.0/3_tool_2/tvgen/load_store_v3
#   ./sweep_a1_channel.sh [START_TILE] [TOTAL_TILES] [COUNT_PER_RUN] [SEED]
# 结果归档：sweep_out/a1_channel_<ts>/t<start>_c<count>/{run.log,verification_summary.log,...}
# 每次运行后立刻收割（run_rtl_test_v3.sh 下次会 rm -rf case 目录）。
set -u

START0=${1:-0}
TOTAL=${2:-500}
NT=${3:-15}
SEED=${4:-125455}

HERE="$(cd "$(dirname "$0")" && pwd)"
SIM=/home/jiabao.he/ipset_matmul_f16_922/ipset/1_ip/GPLPU/v1.0/2_verification/aiacc/testbench/sim
CASE=$SIM/MatMul_f16/lcs
ARC=$HERE/sweep_out/a1_channel_$(date +%m%d_%H%M)
mkdir -p "$ARC"

echo "sweep: tiles [$START0, $TOTAL), $NT tiles/run, seed=$SEED"
echo "archive: $ARC"
echo "start_time: $(date +%F_%T)" | tee "$ARC/index.txt"

s=$START0
nfail=0
while [ "$s" -lt "$TOTAL" ]; do
    c=$NT
    [ $((s + c)) -gt "$TOTAL" ] && c=$((TOTAL - s))
    d=$ARC/t$(printf %03d "$s")_c${c}
    mkdir -p "$d"
    t0=$(date +%s)
    env MM_M1_GEMV_A1=1 MM_M=1 K_TOTAL=4096 MM_N=32000 \
        MM_N_TILE_START=$s MM_N_TILE_COUNT=$c SKIP_GEN_BUILD=1 \
        ./run_rtl_test_v3.sh MatMul_f16 --seed "$SEED" --no-rebuild >"$d/run.log" 2>&1
    rc=$?
    t1=$(date +%s)

    # ---- 收割（下一轮会 rm -rf $CASE）----
    cp -a "$CASE/meta_v3.json" "$d/" 2>/dev/null
    for f in verification_summary.log verify_ddr.log compare_ur.log final.log; do
        cp -a "$CASE/results.aiacc_ms.typ/$f" "$d/" 2>/dev/null
    done
    overall=$(grep -h '^OVERALL=' "$d/verification_summary.log" 2>/dev/null | head -1)

    # meta  sanity：本次 case 的 tile 起点必须等于 s（防串档）
    meta_start=$(env -u PYTHONHOME -u PYTHONPATH python3 -c \
        "import json;print(json.load(open('$d/meta_v3.json'))['n_tile_idx'])" 2>/dev/null)

    if [ "$rc" != "0" ] || [ "$overall" != "OVERALL=PASS" ] || [ "$meta_start" != "$s" ]; then
        nfail=$((nfail + 1))
        # FAIL：把 dumps 也留下用于调试
        cp -a "$CASE/results.aiacc_ms.typ/dumps" "$d/" 2>/dev/null
        echo "FAIL start=$s count=$c rc=$rc overall=$overall meta_start=$meta_start" | tee -a "$ARC/index.txt"
    else
        echo "PASS start=$s count=$c rc=0 wall=$((t1 - t0))s" >>"$ARC/index.txt"
        echo "PASS start=$s count=$c wall=$((t1 - t0))s"
    fi
    s=$((s + c))
done

echo "---- sweep done: $(( (TOTAL - START0 + NT - 1) / NT )) runs, $nfail failed ----" | tee -a "$ARC/index.txt"
echo "archive: $ARC"
[ "$nfail" = "0" ] && echo "SWEEP_OVERALL=PASS" | tee -a "$ARC/index.txt" || echo "SWEEP_OVERALL=FAIL" | tee -a "$ARC/index.txt"
exit "$nfail"
