#!/usr/bin/env bash
# Public entry: prepare_llama2_7b.sh <llama_op> <primitive> [args...]
#            or prepare_llama2_7b.sh site <layer0_site> [args...]
#
# Tree: scripts/llama2_7b_data_prepare/<llama_op>/<primitive>/prepare_site.sh
# Cases: sim/llama2_7b/<llama_op>/<primitive>/<site>/pXX/
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<'EOF'
Usage:
  prepare_llama2_7b.sh <llama_op> <primitive> [args...]
  prepare_llama2_7b.sh site <layer0_site> [args...]

Llama ops / primitives:
  cat     / cat
  rotary  / mul
  act_fn  / mul
  lnorm   / rsqrt | weight
  marlin  / bitwise_and

Examples:
  prepare_llama2_7b.sh cat cat --dump DIR --site TAG --part 0 --base 0 --m 128 --total 2294
  prepare_llama2_7b.sh rotary mul --site 03_rotary_0073
  prepare_llama2_7b.sh act_fn mul --site 13_act_fn
  prepare_llama2_7b.sh lnorm rsqrt --site 01_rsqrt_in
  prepare_llama2_7b.sh marlin bitwise_and
  prepare_llama2_7b.sh site 03_rotary_0073
EOF
}

# prints: "<llama_op> <prim>"
infer_from_site() {
  local site="$1"
  case "$site" in
    01_rsqrt_in|11_rsqrt_post) echo "lnorm rsqrt" ;;
    02_weight_in|12_weight_post) echo "lnorm weight" ;;
    03_rotary_*|04_rotary_*|05_rotary_*|06_rotary_*|07_rotary_*|08_rotary_*|09_rotary_*|10_rotary_*)
      echo "rotary mul"
      ;;
    13_act_fn) echo "act_fn mul" ;;
    r1r2_L27_qkv_zeros_shift4_maskf) echo "marlin bitwise_and" ;;
    *)
      echo "无法从 site 推断 llama_op/primitive: $site" >&2
      exit 2
      ;;
  esac
}

ARG1="${1:-}"
[[ -n "$ARG1" ]] || { usage; exit 2; }
shift || true

if [[ "$ARG1" == "-h" || "$ARG1" == "--help" ]]; then
  usage
  exit 0
fi

if [[ "$ARG1" == "site" ]]; then
  SITE="${1:?usage: prepare_llama2_7b.sh site <site>}"
  shift
  # shellcheck disable=SC2046
  set -- $(infer_from_site "$SITE") --site "$SITE" "$@"
  ARG1="$1"; shift
fi

LLAMA_OP="$ARG1"
PRIM="${1:-}"
[[ -n "$PRIM" ]] || { usage; exit 2; }
shift || true

PLUGIN="${SCRIPT_DIR}/${LLAMA_OP}/${PRIM}/prepare_site.sh"
[[ -f "$PLUGIN" ]] || {
  echo "缺少插件: ${LLAMA_OP}/${PRIM} ($PLUGIN)" >&2
  usage
  exit 2
}

exec bash "$PLUGIN" "$@"
