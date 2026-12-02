#!/usr/bin/env bash
# Recreate the environment on the cluster's CUDA/PyTorch image.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
base_py="${BASE_PYTHON:-/opt/conda/envs/ai/bin/python}"
"$base_py" -m venv --system-site-packages stage1/venv
stage1/venv/bin/python -m pip install 'transformers==4.57.1' 'huggingface_hub==0.36.2' \
  'diffusers==0.35.2' 'imageio==2.38.2' 'imageio-ffmpeg==0.8.2' 'decord==0.6.0'
source scripts/stage1_env.sh
"$VICEDIT_PYTHON" train.py --help >/dev/null
