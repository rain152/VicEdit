#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/stage1_env.sh"
cd "$vic_root"
scope="${STAGE1_SCOPE:-full}"
smoke=false
case "${1:-}" in
  --smoke) smoke=true; scope=available ;;
  --status) shift; exec "$VICEDIT_PYTHON" scripts/stage1_check.py --status "$@" ;;
  --check-only) shift; exec "$VICEDIT_PYTHON" scripts/stage1_check.py --scope "$scope" "$@" ;;
  --help|-h) echo "STAGE1_SCOPE=full|public|available bash scripts/train_stage1.sh [--status | --check-only [--hash] | --smoke]"; exit 0 ;;
  "") ;;
  *) echo "Unknown argument: $1" >&2; exit 2 ;;
esac
node_count="${NUM_MACHINES:-${WORLD_SIZE:-1}}"
node_rank="${MACHINE_RANK:-${RANK:-0}}"
procs="${NPROC_PER_NODE:-$("$VICEDIT_PYTHON" -c 'import torch; print(torch.cuda.device_count())')}"
(( procs > 0 )) || { echo "No visible CUDA GPUs" >&2; exit 1; }
if (( node_count > 1 )); then
  : "${MASTER_ADDR:?Set MASTER_ADDR to the first node}" "${STAGE1_RUN_ID:?Set the same STAGE1_RUN_ID on all nodes}"
fi
out="${OUTPUT_PATH:-$vic_root/ckpt/stage1_${scope}_${STAGE1_RUN_ID:-$(date +%Y%m%d_%H%M%S)}}"
epochs=2; frames=81; grad_accum=2; save_every=2000
subset_args=(); video_args=()
if "$smoke"; then
  (( node_count == 1 && node_rank == 0 )) || { echo "--smoke requires one node" >&2; exit 2; }
  procs=1; epochs=1; frames=5; grad_accum=1; save_every=1
  subset_args=(--one-sample)
  video_args=(--height 128 --width 160 --mllm_max_frame 4)
  out="${OUTPUT_PATH:-$(mktemp -d "$vic_root/stage1/smoke.XXXXXXXX")}"
fi
mkdir -p "$out"
snapshot="$out/train.csv"
if (( node_rank == 0 )); then
  [[ ! -e "$snapshot" ]] || { echo "$snapshot already exists: choose a fresh OUTPUT_PATH or STAGE1_RUN_ID" >&2; exit 1; }
  "$VICEDIT_PYTHON" scripts/stage1_check.py --scope "$scope" --snapshot "$snapshot" "${subset_args[@]}"
else
  for ((i=0; i<600; i++)); do [[ -s "$snapshot" ]] && break; sleep 1; done
  [[ -s "$snapshot" ]] || { echo "Training snapshot missing on shared filesystem: $snapshot" >&2; exit 1; }
fi
data_root="${STAGE1_DATA_ROOT:-$vic_root/stage1/data}"
models="$("$VICEDIT_PYTHON" - <<'PY'
import json
from pathlib import Path
wan=Path('models/Wan-AI/Wan2.2-TI2V-5B').resolve()
index=json.loads((wan/'diffusion_pytorch_model.safetensors.index.json').read_text())
print(json.dumps([[str(wan/p) for p in sorted(set(index['weight_map'].values()))], str(wan/'Wan2.2_VAE.pth')]))
PY
)"
# Keep training offline and in the foreground; propagate the actual training exit code.
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
"$VICEDIT_PYTHON" -m accelerate.commands.launch \
  --main_process_ip "${MASTER_ADDR:-127.0.0.1}" --main_process_port "${MASTER_PORT:-23567}" \
  --num_machines "$node_count" --machine_rank "$node_rank" --num_processes "$((node_count * procs))" \
  --mixed_precision bf16 --use_deepspeed --zero_stage 3 --zero3_init_flag false \
  --zero3_save_16bit_model true --offload_optimizer_device cpu \
  --deepspeed_multinode_launcher standard --gradient_accumulation_steps "$grad_accum" \
  train.py --dataset_base_path "$data_root" --vid_dataset_metadata_path "$snapshot" \
  --data_file_keys src_video,tgt_video --dataset_repeat 1 --num_frames "$frames" --max_pixels 360000 "${video_args[@]}" \
  --mllm_model "$vic_root/models/Qwen2.5-VL-3B-Instruct" --model_paths "$models" \
  --checkpoint "$vic_root/ckpt/kiwi_edit_instruct_720p.safetensors" \
  --trainable_models dit --freeze_mllm \
  --lora_base_model mllm.model.model.language_model --lora_target_modules q_proj,k_proj,v_proj,o_proj \
  --lora_rank 64 --extra_inputs source_input --learning_rate 1e-5 --num_epochs "$epochs" \
  --gradient_accumulation_steps "$grad_accum" --remove_prefix_in_ckpt pipe. --save_steps "$save_every" \
  --project_name kiwi_edit --exp_name "stage1_$scope" --output_path "$out"
if "$smoke"; then
  "$VICEDIT_PYTHON" - "$out/step-1.safetensors" "$vic_root/ckpt/kiwi_edit_instruct_720p.safetensors" <<'PYTHON'
from safetensors import safe_open
import sys
import torch
with safe_open(sys.argv[1], framework="pt") as trained, safe_open(sys.argv[2], framework="pt") as initial:
    expected = {name for name in initial.keys() if name.startswith("dit.")}
    assert set(trained.keys()) == expected, "Stage 1 must save only the trainable DiT tensors"
    deltas = []
    for name in ("dit.blocks.0.self_attn.q.bias", "dit.blocks.0.self_attn.q.weight"):
        updated, before = trained.get_tensor(name), initial.get_tensor(name)
        assert torch.isfinite(updated).all(), f"non-finite tensor: {name}"
        deltas.append(torch.count_nonzero(updated != before).item())
    assert any(deltas), "smoke optimizer step did not update sampled weights"
print("Smoke passed: one real optimizer step; verified the DiT-only checkpoint.")
PYTHON
  # This single-sample checkpoint is a test artifact, never a training initialization.
  rm -- "$out/step-1.safetensors"
fi
