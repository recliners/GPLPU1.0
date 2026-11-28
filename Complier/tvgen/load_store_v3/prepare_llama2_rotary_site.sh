#!/usr/bin/env bash
# Compatibility wrapper → prepare_llama2_7b.sh rotary mul
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../scripts/llama2_7b_data_prepare" && pwd)"
SITE="${1:-03_rotary_0073}"
exec bash "${ROOT}/prepare_llama2_7b.sh" rotary mul --site "$SITE"
