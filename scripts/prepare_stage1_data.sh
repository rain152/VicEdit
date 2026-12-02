#!/usr/bin/env bash
# Safe to re-run after an interruption. A file lock prevents concurrent writers.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/stage1_env.sh"
cd "$vic_root"
"$VICEDIT_PYTHON" -u scripts/stage1_fetch.py data --streams "${STREAMS_PER_ARCHIVE:-4}"
"$VICEDIT_PYTHON" scripts/stage1_check.py --scope public
