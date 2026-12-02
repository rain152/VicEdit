# Source this file from bash to use the project environment.
vic_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export VICEDIT_PYTHON="${VICEDIT_PYTHON:-$vic_root/stage1/venv/bin/python}"
export CUDA_HOME="${CUDA_HOME:-/opt/conda/envs/ai}"
export PATH="$(dirname "$VICEDIT_PYTHON"):$CUDA_HOME/bin:$PATH"
if [[ -d "$CUDA_HOME/targets/x86_64-linux/include" ]]; then
  export CPATH="$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}"
fi
export LIBRARY_PATH="$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$vic_root/stage1/torch_extensions}"
export MAX_JOBS="${MAX_JOBS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
