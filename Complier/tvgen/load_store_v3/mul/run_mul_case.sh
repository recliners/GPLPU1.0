#!/usr/bin/env bash

# -e: exit the script if any command fails
# -u: exit the script if any variable is used uninitialized
# -o pipefail: exit the script if any command in a pipeline fails
set -euo pipefail

# =============================================================================
# mul MUL_CASE 独立 runner (aiacc_smtools_v2 + smsim)
#
# 与共享脚本 run_rtl_test_v3.sh 的 MUL_CASE 分流完全等价, 但不改共享脚本一行;
# 参考 cat/run_cat_full.sh 的独立 runner 先例。
#
#   MUL_CASE=<n> ./run_rtl_test_v3.sh mul ...   ==   ./run_mul_case.sh <n> ...
#
# Flow:
#   1) compile gen_mul_lsu_case
#   2) generate sim/mul/case<n>_lcs (micro-instructions + data + expected tiles + meta)
#   3) smsim -s aiacc_ms (local_setup auto-generates data_list + plusargs)
#   4) UR compare (smsim post)
#   5) DDR/tile compare (smsim post; mulcase 真实结果看 verification_summary.log)
#
# Usage:
#   ./run_mul_case.sh <1..7> [--seed N] [--no-rebuild]
#   ./run_mul_case.sh 6 --seed 12345
#   MUL_TILES_PER_SIM=4 MUL_BASE_TILE=32 ./run_mul_case.sh 1   # case 1 分片
#
# 环境变量(生成器 MulCaseSpec::from_env 直接读取, 本脚本只做透传):
#   MUL_TILES_PER_SIM   每 SMC 本次仿真的 tile 数(M; case 1 分片用)
#   MUL_BASE_TILE       本次仿真起始全局 tile(分片用)
#   MUL_VIN_VOUT=0      关闭 VIN/VOUT 直通, 回直连路由(调试用)
# =============================================================================

# set the absolute path of this script's directory
# GPLPU/v1.0/3_tool/tvgen/load_store_v3/mul
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# set the absolute path of load_store_v3
LSU_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# set the absolute path of the tvgen directory
# GPLPU/v1.0/3_tool/tvgen
TVGEN_DIR="$(cd "${LSU_DIR}/.." && pwd)"

# set the absolute path of the workspace root
# GPLPU/v1.0
WKSP="$(cd "${TVGEN_DIR}/../.." && pwd)"

# set the path to the testbench directory
# GPLPU/v1.0/2_verification/aiacc/testbench
TB_DIR="${WKSP}/2_verification/aiacc/testbench"

# set the path to the simulation output directory
# GPLPU/v1.0/2_verification/aiacc/testbench/sim
SIM_DIR="${TB_DIR}/sim"

# set the path to the smsim environment setup script
# GPLPU/v1.0/2_verification/aiacc/testbench/scripts/smsim/env_smtools.sh
ENV_SH="${TB_DIR}/scripts/smsim/env_smtools.sh"

# source the environment script if it exists (provides the smsim binary, etc.)
# shellcheck disable=SC1090
[[ -f "$ENV_SH" ]] && source "$ENV_SH"

# the MUL_CASE id (1..7), default empty
MUL_CASE_ID=""

# set the seed, default is the current timestamp
SEED="$(date +%s)"

# set the rebuild flag, default is 1 (force rebuild)
REBUILD=1

# parse the arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --seed)        SEED="$2"; shift 2;;
        --no-rebuild)  REBUILD=0; shift;;
        -*)            echo "unknown option: $1"; exit 1;;
        *)             MUL_CASE_ID="$1"; shift;;
    esac
done

# if the case id is not set, print the usage and exit
[[ -z "$MUL_CASE_ID" ]] && {
    echo "usage: $0 <1..8> [--seed N] [--no-rebuild]"
    exit 1
}

# validate the case id
[[ "$MUL_CASE_ID" =~ ^[1-8]$ ]] || {
    echo "error: MUL_CASE must be 1..8 (0 = 经典回归请用 run_rtl_test_v3.sh mul)"
    exit 1
}

# check that the smsim binary is available before running anything
command -v smsim >/dev/null || { echo "error: smsim not found, please source $ENV_SH first"; exit 1; }

# export MUL_CASE: 生成器 MulCaseSpec::from_env / smsim post 钩子靠环境变量识别
export MUL_CASE="$MUL_CASE_ID"

# set the case name / relative dir (与 run_rtl_test_v3.sh 的 MUL_CASE 分流同名)
CASE_NAME="mul_case${MUL_CASE_ID}_lcs"
CASE_REL="mul/case${MUL_CASE_ID}_lcs"

# set the absolute path to the case directory
# GPLPU/v1.0/2_verification/aiacc/testbench/sim/mul/case<n>_lcs
CASE_ABS="${SIM_DIR}/${CASE_REL}"

# set the path to the HBM initialization directory
HBM_DIR="${CASE_ABS}/hbm_init"

# set the path to the output directory
# GPLPU/v1.0/3_tool/tvgen/load_store_v3/out
OUT_DIR="${LSU_DIR}/out"

# set the path to the generator binary
GEN_BIN="${OUT_DIR}/gen_mul_lsu_case"

# create the output and operator directories if they do not exist
mkdir -p "$OUT_DIR" "${SIM_DIR}/mul"

# 磁盘预警: RTL 仿真 FSDB 约 50-550MB
AVAIL_KB=$(df -Pk "$TB_DIR" | awk 'NR==2 {print $4}')
if (( AVAIL_KB < 1024*1024 )); then
    echo "warning: 磁盘剩余不足 1GB ($(df -h "$TB_DIR" | awk 'NR==2 {print $4}')), 仿真写盘可能失败"
fi

# print the summary information
echo "=============================================="
echo " mul MUL_CASE via smsim (aiacc_smtools_v2)"
echo " MUL_CASE: $MUL_CASE_ID"
echo " MUL_TILES_PER_SIM: ${MUL_TILES_PER_SIM:-<generator default>}"
echo " MUL_BASE_TILE: ${MUL_BASE_TILE:-<generator default>}"
echo " Seed: $SEED"
echo " WKSP: $WKSP"
echo " Case: $CASE_REL"
echo " smsim -s aiacc_ms"
echo " Rebuild(smbuild): $REBUILD"
echo "=============================================="

# ----------------------------------------------------------------------------
# Step 1: Compile the L-C-S generator
# ----------------------------------------------------------------------------
echo ""; echo "[1/5] Compile mul L-C-S generator..."

LSU_MAIN="${SCRIPT_DIR}/gen_mul_lsu_case.cpp"
LSU_OP_SRC="${SCRIPT_DIR}/mul_lsu_op.cpp"

[[ -f "$LSU_MAIN" && -f "$LSU_OP_SRC" ]] || {
    echo "error: gen_mul_lsu_case.cpp / mul_lsu_op.cpp not found in ${SCRIPT_DIR}"; exit 1
}

# change to the tvgen directory
cd "$TVGEN_DIR"

# collect the operator source files (与 run_rtl_test_v3.sh 完全相同的清单/排除规则)
OP_SRCS=$(find op -name "*.cpp" | grep -vE "/(div|div_scalar|select|expand|Mean-dim|mul_scalar|softmax|sigmoid|add|cos|exp|neg|unsqueeze|matmul_f16|matmul_nt_w4f16|silu)/" | grep -vE "/test_" | grep -vE "_main\.cpp$" | tr '\n' ' ')

# collect the IQ source files
IQ_SRCS=$(find iq -name "*.cpp" | tr '\n' ' ')

# compile the L-C-S generator; suppress output and fail on any error line
g++ -std=c++17 \
    -O2 \
    -fno-stack-protector \
    -I"$TVGEN_DIR" \
    -I"$TVGEN_DIR/app" \
    "$LSU_MAIN" \
    "$LSU_DIR/lsu_op_base.cpp" \
    "$LSU_OP_SRC" \
    $OP_SRCS $IQ_SRCS \
    app/tvgen_core.cpp \
    app/tvgen_dynamic.cpp \
    app/simulator_config_gen.cpp \
    app/app_json_parser.cpp \
    app/fp16_utils.cpp \
    math_utils/newton_method/newton_method.cpp \
    math_utils/taylor_series/taylor_series.cpp \
    -o "$GEN_BIN" 2>&1 | grep -iE "error" && { echo "compilation failed"; exit 1; } || true

# if the generator binary is not executable, print the error and exit
[[ -x "$GEN_BIN" ]] || { echo "error: generator binary not produced"; exit 1; }

# ----------------------------------------------------------------------------
# Step 2: Generate micro-instructions + data + expected tiles + meta
# ----------------------------------------------------------------------------
echo ""; echo "[2/5] Generate case${MUL_CASE_ID} (seed=$SEED) -> $CASE_ABS ..."

# remove any previous case directory
rm -rf "$CASE_ABS"

# recreate the HBM initialization directory
mkdir -p "$HBM_DIR"

# run the generator to produce the case (MUL_CASE/MUL_TILES_PER_SIM/MUL_BASE_TILE 走环境)
"$GEN_BIN" "$CASE_ABS" "$HBM_DIR" "$SEED"

# ----------------------------------------------------------------------------
# Step 3: Run smsim (local_setup auto-generates data_list + plusargs)
# ----------------------------------------------------------------------------
echo ""; echo "[3/5] smsim -s aiacc_ms ..."

# set the path to the smsim log file
LOG="${OUT_DIR}/${CASE_NAME}_smsim.log"

# change to the case directory
cd "$CASE_ABS"

# build the smsim argument list
SMSIM_ARGS=(-s aiacc_ms -vcs -immed -rm_prev_results)

# force a rebuild: clear the stale build directory to avoid an old testbench
if [[ $REBUILD -eq 1 ]]; then
    rm -rf "${TB_DIR}/build/vcs/aiacc_ms"
    # regenerate the VCS filelists from the 1_cell rlists before the compile
    python3 "${TB_DIR}/scripts/configure_workspace.py"
else
    SMSIM_ARGS+=(-simonly)
fi

# run smsim and capture its exit code
set +e
smsim "${SMSIM_ARGS[@]}" > "$LOG" 2>&1
SMSIM_RC=$?
set -e
echo "  smsim exit=$SMSIM_RC"

# print the interesting lines from the log for a quick status check
grep -E "PASSED|FAILED|COMPLETED|Error|Summary|auto plusargs|multi_inst_stage" "$LOG" | tail -40 || true

# locate the results directory produced by smsim
RESULT_DIR=$(ls -d "$CASE_ABS"/results.aiacc_ms.* 2>/dev/null | head -1 || true)

# move the log into the results directory if it exists
if [[ -n "$RESULT_DIR" ]]; then
    echo "  results: $RESULT_DIR"
    mv -f "$LOG" "${RESULT_DIR}/smsim_console.log"
    LOG="${RESULT_DIR}/smsim_console.log"
fi

# ----------------------------------------------------------------------------
# Step 4: Read the UR comparison results generated by smtools post
# (mulcase 分支下 post 不写 compare_ur.log, missing 属正常装饰性输出)
# ----------------------------------------------------------------------------
echo ""; echo "[4/5] UR compare (smsim post)..."

# set the path to the UR comparison log
UR_LOG="${RESULT_DIR}/compare_ur.log"

# print the summary lines from the UR comparison log
if [[ -f "$UR_LOG" ]]; then
    grep -E "Summary:|PASS|FAIL" "$UR_LOG" || true
else
    echo "  missing: $UR_LOG (mulcase 分支正常: 真实结果见 [5/5])"
fi

# ----------------------------------------------------------------------------
# Step 5: Read the tile/DDR comparison results generated by smtools post
# ----------------------------------------------------------------------------
echo ""; echo "[5/5] Tile/DDR compare (smsim post)..."

# set the path to the DDR comparison log
DDR_LOG="${RESULT_DIR}/verify_ddr.log"

# set the path to the verification summary log
SUMMARY_LOG="${RESULT_DIR}/verification_summary.log"

# print the summary lines from the DDR comparison log
if [[ -f "$DDR_LOG" ]]; then
    grep -E "V3-.*Summary|PASS|FAIL" "$DDR_LOG" || true
else
    echo "  missing: $DDR_LOG (mulcase 分支正常: 真实结果见下方 summary)"
fi

# mulcase 分支的真实结果: verify_mul_tiles.py 逐 tile 位级比对
if [[ -f "$SUMMARY_LOG" ]]; then
    grep -E "OVERALL|tiles|MISMATCH|FAIL|PASS" "$SUMMARY_LOG" | head -20 || true
fi

# derive the verification exit code from the summary log
if [[ -f "$SUMMARY_LOG" ]] && grep -q '^OVERALL=PASS$' "$SUMMARY_LOG"; then
    VERIFY_RC=0
else
    VERIFY_RC=1
fi

echo ""
echo "=============================================="
echo "  smsim_rc=$SMSIM_RC  verify_rc=$VERIFY_RC"

# locate the expected waveform file
FSDB_EXPECT="${RESULT_DIR}/waves/tb_aiacc_top_multi_inst_stage.fsdb"
if [[ -f "$FSDB_EXPECT" ]]; then
    echo "  Waveform: $FSDB_EXPECT"
    ls -lh "$FSDB_EXPECT"
else
    echo "  Waveform: not generated ($FSDB_EXPECT)"
fi
echo "  Log: $LOG"
echo "  Compare summary: $SUMMARY_LOG"
echo "=============================================="

# exit with the smsim exit code if the simulation failed
if [[ $SMSIM_RC -ne 0 ]]; then
    exit "$SMSIM_RC"
fi

# otherwise exit with the verification exit code
exit "$VERIFY_RC"
