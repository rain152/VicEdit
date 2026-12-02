#!/usr/bin/env bash
# Paper Appendix D.1: Stage 2 trains context modules + MLLM LoRA64;
# Stage 3 additionally trains DiT LoRA32. Backbones and source embedder stay frozen.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/stage1_env.sh"
cd "$vic_root"
stage="${1:?Expected stage 2 or 3}"
shift
case "$stage" in 2|3) ;; *) echo "Expected stage 2 or 3" >&2; exit 2 ;; esac
dry_run=false
check_only=false
case "${1:-}" in
  --dry-run) dry_run=true; shift ;;
  --check-only) check_only=true; shift ;;
  --help|-h)
    echo "STAGE1_CHECKPOINT=... ICL_DATA_ROOT=... bash scripts/train_stage2.sh [--dry-run|--check-only]"
    echo "Stage 3 additionally requires STAGE2_CHECKPOINT. Optional RESUME_CHECKPOINT, ICL_METADATA, NPROC_PER_NODE, OUTPUT_PATH."
    exit 0 ;;
esac
metadata="${ICL_METADATA:-$vic_root/VicEdit-data/metadata/icl_train_stage2.json}"
data_root="${ICL_DATA_ROOT:-$vic_root/stage1/data}"
kiwi="${KIWI_CHECKPOINT:-$vic_root/ckpt/kiwi_edit_instruct_720p.safetensors}"
stage1_checkpoint="${STAGE1_CHECKPOINT:-<STAGE1_CHECKPOINT>}"
stage2_checkpoint="${STAGE2_CHECKPOINT:-<STAGE2_CHECKPOINT>}"
base_args=(--base_checkpoint "$kiwi" --base_checkpoint "$stage1_checkpoint")
required=("$metadata" "$kiwi" "$stage1_checkpoint")
if [[ "$stage" == 3 ]]; then
  base_args+=(--base_checkpoint "$stage2_checkpoint")
  required+=("$stage2_checkpoint")
fi
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
  base_args+=(--checkpoint "$RESUME_CHECKPOINT")
  required+=("$RESUME_CHECKPOINT")
fi
if ! "$dry_run"; then
  for path in "${required[@]}"; do
    [[ -s "$path" ]] || { echo "Missing required checkpoint/manifest: $path" >&2; exit 2; }
  done
  "$VICEDIT_PYTHON" scripts/check_icl_data.py --metadata "$metadata" --data-root "$data_root"
  if "$check_only"; then exit 0; fi
fi
models="$("$VICEDIT_PYTHON" - <<'PY'
import json
from pathlib import Path
wan = Path('models/Wan-AI/Wan2.2-TI2V-5B').resolve()
index = json.loads((wan / 'diffusion_pytorch_model.safetensors.index.json').read_text())
print(json.dumps([[str(wan / p) for p in sorted(set(index['weight_map'].values()))], str(wan / 'Wan2.2_VAE.pth')]))
PY
)"
procs="${NPROC_PER_NODE:-1}"
nodes="${NUM_MACHINES:-1}"
grad_accum="${GRADIENT_ACCUMULATION_STEPS:-2}"
out="${OUTPUT_PATH:-$vic_root/ckpt/stage${stage}_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}"
trainable="mllm.icl_queries,mllm.icl_modality_embeddings,mllm.icl_instruction_queries,mllm.icl_connector,mllm.icl_query_modulator,mllm.connetor"
dit_args=()
if [[ "$stage" == 3 ]]; then
  dit_args=(--dit_lora_base_model dit --dit_lora_target_modules q,k,v,o,ffn.0,ffn.2 --dit_lora_rank 32)
fi
command=("$VICEDIT_PYTHON" -m accelerate.commands.launch
  --main_process_ip "${MASTER_ADDR:-127.0.0.1}" --main_process_port "${MASTER_PORT:-23568}"
  --num_machines "$nodes" --machine_rank "${MACHINE_RANK:-0}" --num_processes "$((nodes * procs))"
  --mixed_precision bf16 --use_deepspeed --zero_stage 3 --zero3_init_flag false
  --zero3_save_16bit_model true --offload_optimizer_device cpu
  --deepspeed_multinode_launcher standard --gradient_accumulation_steps "$grad_accum"
  "${ICL_ENTRYPOINT:-train_icl_v2.py}" --icl_metadata_path "$metadata" --icl_video_base_path "$data_root"
  --icl_task_types icl_single,icl_pairs,openve_icl --num_frames 81 --dataset_repeat 1 --max_pixels 360000
  --mllm_model "$vic_root/models/Qwen2.5-VL-3B-Instruct" --model_paths "$models"
  --trainable_models "$trainable" --lora_base_model mllm.model.model.language_model
  --lora_target_modules q_proj,k_proj,v_proj,o_proj --lora_rank 64 "${dit_args[@]}"
  --learning_rate 1e-5 --num_epochs 4 --gradient_accumulation_steps "$grad_accum"
  --extra_inputs source_input --mllm_gradient_checkpointing True --find_unused_parameters
  --remove_prefix_in_ckpt pipe. --save_steps "${SAVE_STEPS:-1000}"
  --project_name vicedit --exp_name "stage${stage}" --output_path "$out" "${base_args[@]}" "$@")
if "$dry_run"; then
  echo "Dry run only: checkpoint and media availability have not been validated."
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
exec "${command[@]}"
