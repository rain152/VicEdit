#!/usr/bin/env bash
# Historical entry point; use the shared paper-aligned Stage 2 recipe.
set -euo pipefail
export ICL_ENTRYPOINT="train_icl_v2.py"
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/train_stage2.sh" "$@"
