#!/usr/bin/env bash
# Shared paths / build / list helpers for Llama2-7B prepare plugins.
# Layout: sim/llama2_7b/<llama_op>/<primitive>/<site>/pXX
# shellcheck shell=bash

llama2_prepare_init_paths() {
  local here
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  PREPARE_ROOT="$here"
  TVGEN_DIR="$(cd "${PREPARE_ROOT}/../.." && pwd)"
  WKSP="$(cd "${TVGEN_DIR}/../.." && pwd)"
  LSU_DIR="${TVGEN_DIR}/load_store_v3"
  TB_DIR="${WKSP}/2_verification/aiacc/testbench"
  SIM_ROOT="${TB_DIR}/sim"
  OUT_DIR="${PREPARE_ROOT}/out"
  mkdir -p "$OUT_DIR" "${SIM_ROOT}/lists"
}

# build_gen <src.cpp...> <output_bin>
llama2_build_gen() {
  local output="${*: -1}"
  local srcs=("${@:1:$#-1}")
  (
    cd "$TVGEN_DIR"
    local OP_SRCS=()
    local IQ_SRCS=()
    if command -v rg >/dev/null 2>&1; then
      mapfile -t OP_SRCS < <(
        rg --files op -g '*.cpp' |
          rg -v '/(div|div_scalar|select|expand|Mean-dim|mul_scalar|softmax|sub|add|cos|exp|neg|pow|unsqueeze)/|/test_|_main\.cpp$'
      )
      mapfile -t IQ_SRCS < <(rg --files iq -g '*.cpp')
    else
      shopt -s globstar nullglob
      local s
      for s in op/**/*.cpp; do
        case "$s" in
          op/div/*|op/div_scalar/*|op/select/*|op/expand/*|op/Mean-dim/*|\
          op/mul_scalar/*|op/softmax/*|op/sub/*|op/add/*|op/cos/*|\
          op/exp/*|op/neg/*|op/pow/*|op/unsqueeze/*|*/test_*|*_main.cpp)
            ;;
          *) OP_SRCS+=("$s") ;;
        esac
      done
      IQ_SRCS=(iq/**/*.cpp)
    fi
    local COMMON_SRCS=(
      app/tvgen_core.cpp
      app/tvgen_dynamic.cpp
      app/simulator_config_gen.cpp
      app/app_json_parser.cpp
      app/fp16_utils.cpp
      math_utils/newton_method/newton_method.cpp
      math_utils/taylor_series/taylor_series.cpp
    )
    local incs=(-I"$TVGEN_DIR" -I"$TVGEN_DIR/app" -I"$LSU_DIR")
    local s
    for s in "${srcs[@]}"; do
      incs+=(-I"$(dirname "$s")")
    done
    g++ -std=c++17 -O2 -fno-stack-protector \
      "${incs[@]}" \
      "${srcs[@]}" \
      load_store_v3/lsu_op_base.cpp \
      "${OP_SRCS[@]}" "${IQ_SRCS[@]}" "${COMMON_SRCS[@]}" \
      -o "$output"
  )
}

llama2_ensure_gen() {
  local bin="$1"
  shift
  if [[ ! -x "$bin" || "${FORCE_REBUILD_GEN:-0}" == "1" ]]; then
    echo "[prepare] build $(basename "$bin")"
    llama2_build_gen "$@" "$bin"
  fi
}

# sim/llama2_7b/<llama_op>/<prim>/<site>/pXX
llama2_case_rel() {
  local llama_op="$1" prim="$2" site="$3" part="$4"
  printf 'llama2_7b/%s/%s/%s/p%02d' "$llama_op" "$prim" "$site" "$part"
}

llama2_list_rel() {
  local llama_op="$1" prim="$2" site="$3"
  printf 'lists/llama2_7b_%s_%s_%s.list' "$llama_op" "$prim" "$site"
}

# Site dir (meta/logs live next to pXX): sim/llama2_7b/<llama_op>/<prim>/<site>
llama2_site_root() {
  local llama_op="$1" prim="$2" site="$3"
  printf '%s/llama2_7b/%s/%s/%s' "$SIM_ROOT" "$llama_op" "$prim" "$site"
}

# Back-compat name used by prepare plugins.
llama2_product_root() {
  llama2_site_root "$@"
}

llama2_write_list() {
  local llama_op="$1" prim="$2" site="$3" last_part="$4" header="${5:-}"
  local list_abs="${SIM_ROOT}/$(llama2_list_rel "$llama_op" "$prim" "$site")"
  local p
  {
    [[ -n "$header" ]] && echo "$header"
    for ((p = 0; p <= last_part; p++)); do
      echo "$(llama2_case_rel "$llama_op" "$prim" "$site" "$p")"
    done
  } >"$list_abs"
  echo "$list_abs"
}

llama2_write_site_meta() {
  local product_root="$1"
  shift
  mkdir -p "$product_root"
  {
    for kv in "$@"; do
      echo "$kv"
    done
  } | tee "${product_root}/site_meta.env"
}

llama2_write_verify_env() {
  local case_abs="$1"
  shift
  {
    for kv in "$@"; do
      echo "$kv"
    done
  } >"${case_abs}/llama_verify.env"
}

llama2_nsim() {
  local total="$1" span="$2"
  echo $(((total + span - 1) / span))
}
