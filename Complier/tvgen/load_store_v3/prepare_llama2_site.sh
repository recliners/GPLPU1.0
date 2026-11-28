#!/usr/bin/env bash
# Compatibility wrapper → scripts/llama2_7b_data_prepare/prepare_llama2_7b.sh site
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../scripts/llama2_7b_data_prepare" && pwd)"
SITE="${1:?usage: prepare_llama2_site.sh <site>}"
shift || true
exec bash "${ROOT}/prepare_llama2_7b.sh" site "$SITE" "$@"
