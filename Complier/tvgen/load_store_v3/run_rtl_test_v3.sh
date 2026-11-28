#!/usr/bin/env bash

# -e: exit the script if any command fails
# -u: exit the script if any variable is used uninitialized
# -o pipefail: exit the script if any command in a pipeline fails
set -euo pipefail

# =============================================================================
# load_store_v3 one-click RTL test (aiacc_smtools_v2 + smsim)
#
# Flow:
#   1) compile gen_<op>_lsu_case
#   2) generate <op>_lcs case (micro-instructions + data + golden)
#   3) smsim -s aiacc_ms (local_setup auto-generates data_list + plusargs)
#   4) verify_ddr_v3.py
#
# Usage:
#   ./run_rtl_test_v3.sh <sub|mul|bitwise_and|cat|mm|pow|add|padd|MatMul_f16|MatMul_NT_w4f16|exp|sigmoid|softmax|silu> [--seed N] [--no-rebuild]
#   ./run_rtl_test_v3.sh bitwise_and --seed 20260727
#   ./run_rtl_test_v3.sh sub --seed 20260906
#
# Dependencies:
#   This script auto-sources env_smtools.sh from the workspace.
# =============================================================================

# set the absolute path of the script's directory as SCRIPT_DIR
# GPLPU/v1.0/3_tool/tvgen/load_store_v3
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# set the absolute path of the tvgen directory (parent of load_store_v3)
# GPLPU/v1.0/3_tool/tvgen
TVGEN_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# set the absolute path of the workspace root
# GPLPU/v1.0
WKSP="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

# set the path to the testbench directory
# GPLPU/v1.0/2_verification/aiacc/testbench
TB_DIR="${WKSP}/2_verification/aiacc/testbench"

# set the path to the multi-stage simulation scripts
# GPLPU/v1.0/2_verification/aiacc/testbench/scripts/sim_multi_stage
MS_DIR="${TB_DIR}/scripts/sim_multi_stage"

# set the path to the simulation output directory
# GPLPU/v1.0/2_verification/aiacc/testbench/sim
SIM_DIR="${TB_DIR}/sim"

# set the path to the smsim environment setup script
# GPLPU/v1.0/2_verification/aiacc/testbench/scripts/smsim/env_smtools.sh
ENV_SH="${TB_DIR}/scripts/smsim/env_smtools.sh"

# source the environment script if it exists (provides the smsim binary, etc.)
# shellcheck disable=SC1090
[[ -f "$ENV_SH" ]] && source "$ENV_SH"

# set the operator name, default is empty
OPERATOR=""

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
        *)             OPERATOR="$1"; shift;;
    esac
done

# if the operator is not set, print the usage and exit
[[ -z "$OPERATOR" ]] && {
    echo "usage: $0 <sub|mul|bitwise_and|cat|mm|pow|add|padd|MatMul_f16|MatMul_NT_w4f16|exp|sigmoid|softmax|silu> [--seed N] [--no-rebuild]"
    exit 1
}

# validate that the operator is supported by the multi-stage smsim flow
[[ "$OPERATOR" == "sub" || "$OPERATOR" == "mul" || "$OPERATOR" == "bitwise_and" || "$OPERATOR" == "cat" || "$OPERATOR" == "mm" || "$OPERATOR" == "pow" || "$OPERATOR" == "add" || "$OPERATOR" == "padd" || "$OPERATOR" == "MatMul_f16" || "$OPERATOR" == "MatMul_NT_w4f16" || "$OPERATOR" == "exp" || "$OPERATOR" == "sigmoid" || "$OPERATOR" == "softmax" || "$OPERATOR" == "silu" ]] || {
    echo "error: the multi-stage smsim flow currently supports sub|mul|bitwise_and|cat|mm|pow|add|padd|MatMul_f16|MatMul_NT_w4f16|exp|sigmoid|softmax|silu";
    exit 1;
}

# the mm generator outputs a single-stage tiled layout by default; the multi-stage flow needs the smi_iq_inst/stage_* layout
# (MatMul_f16 / MatMul_NT_w4f16 由 mm 拆分而来，沿用同一 LSU 生成器口径)
[[ "$OPERATOR" == "mm" || "$OPERATOR" == "MatMul_f16" || "$OPERATOR" == "MatMul_NT_w4f16" ]] && export MM_MULTISTAGE=1

# mm: deterministically pick K_TOTAL in {64,128,256,512} from the seed; the same seed reproduces the same K
# skip if K_TOTAL is explicitly exported (manual debug escape hatch); MM_M=1 (GEMV must be a multiple of 256) does not apply
if [[ ("$OPERATOR" == "mm" || "$OPERATOR" == "MatMul_f16" || "$OPERATOR" == "MatMul_NT_w4f16") && -z "${K_TOTAL:-}" && "${MM_M:-8}" != "1" ]]; then
    if [[ "${OPERATOR}" == "MatMul_NT_w4f16" && "${MM_M:-8}" == "256" ]]; then
        K_TOTAL_CHOICES=(4096 11008)   # prefill 目标 K；小 K 冒烟用显式 K_TOTAL=256 等
    else
        K_TOTAL_CHOICES=(64 128 256 512)
    fi
    export K_TOTAL="${K_TOTAL_CHOICES[$((SEED % ${#K_TOTAL_CHOICES[@]}))]}"
fi

# check that the smsim binary is available before running anything
command -v smsim >/dev/null || { echo "error: smsim not found, please source $ENV_SH first"; exit 1; }

# set the case name, concatenate the operator name and the suffix "lcs"
# <op>_lcs
CASE_NAME="${OPERATOR}_lcs"

# set the relative path to the case directory
# <op>/lcs
CASE_REL="${OPERATOR}/lcs"

# set the absolute path to the case directory
# GPLPU/v1.0/2_verification/aiacc/testbench/sim/<op>/lcs
CASE_ABS="${SIM_DIR}/${CASE_REL}"

# set the path to the HBM initialization directory
# GPLPU/v1.0/2_verification/aiacc/testbench/sim/<op>/lcs/hbm_init
HBM_DIR="${CASE_ABS}/hbm_init"

# set the path to the output directory
# GPLPU/v1.0/3_tool/tvgen/load_store_v3/out
OUT_DIR="${SCRIPT_DIR}/out"

# set the path to the generator binary
# GPLPU/v1.0/3_tool/tvgen/load_store_v3/out/gen_<op>_lsu_case
GEN_BIN="${OUT_DIR}/gen_${OPERATOR}_lsu_case"

# create the output and operator directories if they do not exist
mkdir -p "$OUT_DIR" "${SIM_DIR}/${OPERATOR}"

# print the summary information
echo "=============================================="
echo " load_store_v3 via smsim (aiacc_smtools_v2)"
echo " Operator: $OPERATOR"
echo " Seed: $SEED"
echo " K_TOTAL: ${K_TOTAL:-<generator default>}"
echo " MM_M: ${MM_M:-8}  MM_N: ${MM_N:-64}  MM_N_TILE_START: ${MM_N_TILE_START:-0}  MM_SLOT_MAP: ${MM_SLOT_MAP:-rtl}  MM_OUT_DTYPE: ${MM_OUT_DTYPE:-<default>}"
echo " WKSP: $WKSP"
echo " Case: $CASE_REL"
echo " smsim -s aiacc_ms"
echo " Rebuild(smbuild): $REBUILD"
echo "=============================================="

# ----------------------------------------------------------------------------
# Step 1: Compile the L-C-S generator
# ----------------------------------------------------------------------------
# SKIP_GEN_BUILD=1（3_tool_2 全量 sweep 用）：源码未动时跳过重编（~28s/次），
# 仅复用已存在的 $GEN_BIN；默认行为不变。
if [ "${SKIP_GEN_BUILD:-0}" = "1" ]; then
    echo ""; echo "[1/5] SKIP_GEN_BUILD=1: reuse $GEN_BIN"
    cd "$TVGEN_DIR"
    [[ -x "$GEN_BIN" ]] || { echo "error: generator binary missing: $GEN_BIN"; exit 1; }
else
echo ""; echo "[1/5] Compile $OPERATOR L-C-S generator..."

# find the generator main source file
LSU_MAIN=$(find "$SCRIPT_DIR" -path "*/${OPERATOR}/*" -name "gen_*_lsu_case.cpp" | head -1)

# fall back to searching the script directory for the generator main source file
[[ -z "$LSU_MAIN" ]] && LSU_MAIN=$(find "$SCRIPT_DIR" -maxdepth 1 -name "gen_${OPERATOR}_lsu_case.cpp" | head -1)

# find the operator source file
LSU_OP_SRC=$(find "$SCRIPT_DIR" -path "*/${OPERATOR}/*" -name "*_lsu_op.cpp" | head -1)

# if either source file is missing, print the error and exit
if [[ -z "$LSU_MAIN" || -z "$LSU_OP_SRC" ]]; then
    echo "error: gen_*_lsu_case.cpp / *_lsu_op.cpp not found for ${OPERATOR}"; exit 1
fi

# change to the tvgen directory
# GPLPU/v1.0/3_tool/tvgen
cd "$TVGEN_DIR"

# collect the operator source files, excluding unsupported operators and test files
# (sub stays linked: load_store_v3/sub's LSU wrapper calls op/sub's SubOp library;
#  sigmoid/silu 默认排除，仅在各自用例下与依赖的 exp 一起条件附加)
OP_SRCS=$(find op -name "*.cpp" | grep -vE "/(div|div_scalar|select|expand|Mean-dim|mul_scalar|softmax|sigmoid|add|cos|exp|neg|unsqueeze|silu)/" | grep -vE "/test_" | grep -vE "_main\.cpp$" | tr '\n' ' ')

# add: pull in the final op/add implementation on demand. op/add is excluded
# from the shared OP_SRCS above, and add_op_multi_stage1.cpp carries its own
# main() so it must stay out of the LSU-case build. (merged from upstream main)
if [[ "$OPERATOR" == "add" ]]; then
    OP_SRCS+=" $(find op/add -maxdepth 1 -name '*.cpp' ! -name 'add_op_multi_stage1.cpp' | tr '\n' ' ')"
fi

# exp 仅在跑 exp 用例时附加其算子源，保证 mul/bwa/mm 的 gen 编译集与历史一致
[[ "$OPERATOR" == "exp" ]] && OP_SRCS="$OP_SRCS $(ls op/exp/*.cpp | grep -v _main | tr '\n' ' ')"
# sigmoid 依赖 Phase1=Exp（ExpOp::compile_merged），仅在跑 sigmoid 时附加 sigmoid+exp 源
[[ "$OPERATOR" == "sigmoid" ]] && OP_SRCS="$OP_SRCS $(ls op/sigmoid/*.cpp op/exp/*.cpp 2>/dev/null | grep -v _main | tr '\n' ' ')"
# softmax 依赖 Exp（stage_5 复用 ExpOp::compile_merged），仅在跑 softmax 时附加 softmax+exp 源
[[ "$OPERATOR" == "softmax" ]] && OP_SRCS="$OP_SRCS $(ls op/softmax/*.cpp op/exp/*.cpp 2>/dev/null | grep -v _main | tr '\n' ' ')"
# silu 依赖 Phase0=Sigmoid upcast（SigmoidOp::compile_upcast）与 Phase1=Exp（ExpOp::compile_merged），
# 仅在跑 silu 时附加 silu+sigmoid+exp 源；silu 不在默认排除集内，需排除默认集已收编的重复定义
[[ "$OPERATOR" == "silu" ]] && OP_SRCS="$OP_SRCS $(ls op/silu/*.cpp op/sigmoid/*.cpp op/exp/*.cpp 2>/dev/null | grep -v _main | tr '\n' ' ')"

# collect the IQ source files
IQ_SRCS=$(find iq -name "*.cpp" | tr '\n' ' ')

# compile the L-C-S generator; suppress output and fail on any error line
g++ -std=c++17 \
    -O2 \
    -fno-stack-protector \
    -I"$TVGEN_DIR" \
    -I"$TVGEN_DIR/app" \
    "$LSU_MAIN" \
    "$SCRIPT_DIR/lsu_op_base.cpp" \
    "$LSU_OP_SRC" \
    $OP_SRCS $IQ_SRCS \
    app/tvgen_core.cpp \
    app/tvgen_dynamic.cpp \
    app/simulator_config_gen.cpp \
    app/app_json_parser.cpp \
    app/fp16_utils.cpp \
    math_utils/newton_method/newton_method.cpp \
    math_utils/taylor_series/taylor_series.cpp \
    -lstdc++fs \
    -o "$GEN_BIN" 2>&1 | grep -iE "error" && { echo "compilation failed"; exit 1; } || true

# if the generator binary is not executable, print the error and exit
[[ -x "$GEN_BIN" ]] || { echo "error: generator binary not produced"; exit 1; }

fi  # SKIP_GEN_BUILD
# ----------------------------------------------------------------------------
# Step 2: Generate micro-instructions + data + golden + meta
# ----------------------------------------------------------------------------
echo ""; echo "[2/5] Generate case (seed=$SEED) -> $CASE_ABS ..."

# remove any previous case directory
# GPLPU/v1.0/2_verification/aiacc/testbench/sim/<op>/lcs
rm -rf "$CASE_ABS"

# recreate the HBM initialization directory
# GPLPU/v1.0/2_verification/aiacc/testbench/sim/<op>/lcs/hbm_init
mkdir -p "$HBM_DIR"

# run the generator to produce the case
"$GEN_BIN" "$CASE_ABS" "$HBM_DIR" "$SEED"

# ----------------------------------------------------------------------------
# Step 3: Run smsim (local_setup auto-generates data_list + plusargs)
# ----------------------------------------------------------------------------
echo ""; echo "[3/5] smsim -s aiacc_ms ..."

# set the path to the smsim log file
# GPLPU/v1.0/3_tool/tvgen/load_store_v3/out/<op>_lcs_smsim.log
LOG="${OUT_DIR}/${CASE_NAME}_smsim.log"

# change to the case directory
# GPLPU/v1.0/2_verification/aiacc/testbench/sim/<op>/lcs
cd "$CASE_ABS"

# build the smsim argument list
SMSIM_ARGS=(-s aiacc_ms -vcs -immed -rm_prev_results)

# softmax 归约链长（11 stage、每 SMC 一整行）：默认 10000 拍看门狗在 W>=100 时不够，
# 仅 softmax 附加覆盖，其他算子保持默认
[[ "$OPERATOR" == "softmax" ]] && SMSIM_ARGS+=("+MAX_EXEC_CYCLES=${SOFTMAX_MAX_CYCLES:-60000}")
# exp/silu 大规模测试（LSU_WC 拉高时 body×steps 超 10000 拍）：按需附加覆盖，
# env 不设时取默认 10000，行为与原来完全一致
[[ "$OPERATOR" == "exp" ]] && SMSIM_ARGS+=("+MAX_EXEC_CYCLES=${EXP_MAX_CYCLES:-10000}")
[[ "$OPERATOR" == "silu" ]] && SMSIM_ARGS+=("+MAX_EXEC_CYCLES=${SILU_MAX_CYCLES:-10000}")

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
# ----------------------------------------------------------------------------
echo ""; echo "[4/5] UR compare (smsim post)..."

# set the path to the UR comparison log
UR_LOG="${RESULT_DIR}/compare_ur.log"

# print the summary lines from the UR comparison log
if [[ -f "$UR_LOG" ]]; then
    grep -E "Summary:|PASS|FAIL" "$UR_LOG" || true
else
    echo "  missing: $UR_LOG"
fi

# ----------------------------------------------------------------------------
# Step 5: Read the DDR/numpy comparison results generated by smtools post
# ----------------------------------------------------------------------------
echo ""; echo "[5/5] DDR/numpy compare (smsim post)..."

# set the path to the DDR comparison log
DDR_LOG="${RESULT_DIR}/verify_ddr.log"

# set the path to the verification summary log
SUMMARY_LOG="${RESULT_DIR}/verification_summary.log"

# print the summary lines from the DDR comparison log
if [[ -f "$DDR_LOG" ]]; then
    grep -E "V3-.*Summary|PASS|FAIL" "$DDR_LOG" || true
else
    echo "  missing: $DDR_LOG"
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
