#!/usr/bin/env bash
# Compatibility wrapper → scripts/llama2_7b_data_prepare/cat/cat/prepare_site.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../scripts/llama2_7b_data_prepare" && pwd)"
exec bash "${ROOT}/cat/cat/prepare_site.sh" "$@"
