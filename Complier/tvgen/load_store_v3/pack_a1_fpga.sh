#!/bin/bash
# pack_a1_fpga.sh — A1（64 列/tile）fixed 槽位图 FPGA 打包（只装配不仿真）
# 用法: ./pack_a1_fpga.sh <start:count[:hbm_bytes]> [...]
#   冒烟: MM_N=128 ./pack_a1_fpga.sh 0:2
#   全量: ./pack_a1_fpga.sh 0:128:268435456 128:128:268435456 256:128:268435456 384:116:268435456
# 产物: 2_verification/aiacc/testbench/sim/fpga_pkg/<op>_<case>_fpga_<ts>(.tar.gz)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
SIM=/home/jiabao.he/ipset_matmul_f16_922/ipset/1_ip/GPLPU/v1.0/2_verification/aiacc/testbench/sim
CASE=$SIM/MatMul_f16/lcs
GEN=$HERE/out/gen_MatMul_f16_lsu_case
SEED=125455

[[ -x "$GEN" ]] || { echo "error: generator missing: $GEN"; exit 1; }

for spec in "$@"; do
    IFS=: read -r START COUNT HBM <<<"$spec"
    HBM=${HBM:-1048576}
    echo "=== pkg START=$START COUNT=$COUNT MM_HBM_BYTES=$HBM  $(date +%T) ==="
    rm -rf "$CASE" && mkdir -p "$CASE/hbm_init"
    # MM_SPARSE_S4567/MM_BFEED_VOUT 必开：现行 RTL 走稀疏掩码（out23 无 bit31、out19-22
    # 无 bit32），dense 直连在 FPGA 上会被掩码清零；A′ 必须走 shiftup、B 必须走 vout 桥。
    env MM_MULTISTAGE=1 MM_HBM_BYTES=$HBM MM_M1_GEMV_A1=1 MM_M=1 K_TOTAL=4096 MM_N=${MM_N:-32000} \
        MM_SLOT_MAP=fixed MM_N_TILE_START=$START MM_N_TILE_COUNT=$COUNT \
        MM_SPARSE_S4567=1 MM_BFEED_VOUT=1 \
        "$GEN" "$CASE" "$CASE/hbm_init" "$SEED" || { echo "GEN FAIL start=$START"; exit 1; }
    cd "$SIM"
    env -u PYTHONHOME -u PYTHONPATH python3 \
        ../scripts/sim_multi_stage/generate_data_list_coverage_multi_stage.py MatMul_f16/lcs \
        || { echo "DATALIST FAIL start=$START"; exit 1; }
    env -u PYTHONHOME -u PYTHONPATH python3 package_case_to_fpga.py \
        --case MatMul_f16/lcs --tarball || { echo "PKG FAIL start=$START"; exit 1; }
    env -u PYTHONHOME -u PYTHONPATH python3 - <<EOF
import json
m = json.load(open("$CASE/meta_v3.json"))
print("meta: n_tile_idx=%s n_tile_count=%s stage_count=%s store_byte_base=0x%x" % (
    m.get("n_tile_idx"), m.get("n_tile_count"), m.get("stage_count"), int(m["store_byte_base"])))
t = m.get("tiles", [])
if t:
    print("tiles[0].sbb=0x%x tiles[-1].sbb=0x%x 列窗=[%d,%d)" % (
        int(t[0]["store_byte_base"]), int(t[-1]["store_byte_base"]),
        int(m.get("col_base", 0)), int(m.get("col_base", 0)) + 64*int(m.get("n_tile_count", 1))))
EOF
done
echo ALL_DONE
