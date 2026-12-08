#!/usr/bin/env bash
# One launcher for the three paper stages; recipes live in train.py.
set -euo pipefail

usage() {
  echo "Usage: bash scripts/train.sh --stage 1|2|3 [--dry-run|--check-only] [training arguments]"
  echo "Stage 1 also supports --status, --hash (with --check-only), and --smoke."
  echo "Stage 2 requires STAGE1_CHECKPOINT; Stage 3 also requires STAGE2_CHECKPOINT."
  echo "Paths: ICL_DATA_ROOT, ICL_METADATA, KIWI_CHECKPOINT, RESUME_CHECKPOINT, OUTPUT_PATH."
  echo "Distributed: NPROC_PER_NODE, NUM_MACHINES, MACHINE_RANK, MASTER_ADDR, MASTER_PORT."
}

stage=""
mode=train
training_args=()
while (( $# )); do
  case "$1" in
    --stage)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      stage="$2"; shift 2 ;;
    --dry-run|--check-only|--status|--smoke)
      [[ "$mode" == train ]] || { echo "Choose only one launcher mode" >&2; exit 2; }
      mode="${1#--}"; shift ;;
    --help|-h) usage; exit 0 ;;
    *) training_args+=("$1"); shift ;;
  esac
done
case "$stage" in 1|2|3) ;; *) usage >&2; exit 2 ;; esac
if [[ "$stage" != 1 && ( "$mode" == status || "$mode" == smoke ) ]]; then
  echo "--$mode is only supported in Stage 1" >&2; exit 2
fi

source "$(dirname -- "${BASH_SOURCE[0]}")/stage1_env.sh"
cd "$vic_root"
scope="${STAGE1_SCOPE:-full}"
if [[ "$stage" == 1 && "$mode" == status ]]; then
  exec "$VICEDIT_PYTHON" scripts/stage1_check.py --status "${training_args[@]}"
fi
if [[ "$stage" == 1 && "$mode" == check-only ]]; then
  exec "$VICEDIT_PYTHON" scripts/stage1_check.py --scope "$scope" "${training_args[@]}"
fi

nodes="${NUM_MACHINES:-1}"
node_rank="${MACHINE_RANK:-0}"
procs="${NPROC_PER_NODE:-1}"
if [[ "$stage" == 1 && -z "${NPROC_PER_NODE:-}" && "$mode" != dry-run ]]; then
  procs="$("$VICEDIT_PYTHON" -c 'import torch; print(torch.cuda.device_count())')"
fi
for number in "$nodes" "$procs"; do
  [[ "$number" =~ ^[1-9][0-9]*$ ]] || { echo "GPU and node counts must be positive integers" >&2; exit 2; }
done
[[ "$node_rank" =~ ^[0-9]+$ ]] && (( node_rank < nodes )) || {
  echo "MACHINE_RANK must be between 0 and NUM_MACHINES - 1" >&2; exit 2;
}
if (( nodes > 1 )); then
  : "${MASTER_ADDR:?Set MASTER_ADDR to the first node}"
  if [[ "$stage" == 1 ]]; then
    : "${STAGE1_RUN_ID:?Set the same STAGE1_RUN_ID on all nodes}"
  elif [[ -z "${OUTPUT_PATH:-}" ]]; then
    echo "Set the same OUTPUT_PATH on all nodes" >&2; exit 2
  fi
fi

kiwi="${KIWI_CHECKPOINT:-$vic_root/ckpt/kiwi_edit_instruct_720p.safetensors}"
out="${OUTPUT_PATH:-$vic_root/ckpt/stage${stage}_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}"
grad_accum="${GRADIENT_ACCUMULATION_STEPS:-2}"
save_every="${SAVE_STEPS:-1000}"
base_args=(--base_checkpoint "$kiwi")
data_args=()

if [[ "$stage" == 1 ]]; then
  out="${OUTPUT_PATH:-$vic_root/ckpt/stage1_${scope}_${STAGE1_RUN_ID:-$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}}"
  save_every="${SAVE_STEPS:-2000}"
  subset_args=()
  if [[ "$mode" == smoke ]]; then
    (( nodes == 1 && node_rank == 0 )) || { echo "--smoke requires one node" >&2; exit 2; }
    scope=available; procs=1; grad_accum=1; save_every=1
    subset_args=(--one-sample)
    training_args+=(--num_epochs 1 --num_frames 5 --height 128 --width 160 --mllm_max_frame 4)
    out="${OUTPUT_PATH:-$(mktemp -d "$vic_root/stage1/smoke.XXXXXXXX")}"
  fi
  snapshot="$out/train.csv"
  if [[ "$mode" != dry-run ]]; then
    [[ -s "$kiwi" ]] || { echo "Missing Kiwi checkpoint: $kiwi" >&2; exit 2; }
    mkdir -p "$out"
    if (( node_rank == 0 )); then
      [[ ! -e "$snapshot" ]] || { echo "Snapshot exists: choose a fresh OUTPUT_PATH or STAGE1_RUN_ID" >&2; exit 2; }
      "$VICEDIT_PYTHON" scripts/stage1_check.py --scope "$scope" --snapshot "$snapshot" "${subset_args[@]}"
    else
      for ((i=0; i<600; i++)); do [[ -s "$snapshot" ]] && break; sleep 1; done
      [[ -s "$snapshot" ]] || { echo "Training snapshot missing: $snapshot" >&2; exit 2; }
    fi
  fi
  data_args=(--dataset_base_path "${STAGE1_DATA_ROOT:-$vic_root/stage1/data}"
    --vid_dataset_metadata_path "$snapshot" --data_file_keys src_video,tgt_video)
else
  metadata="${ICL_METADATA:-$vic_root/VicEdit-data/metadata/icl_train_stage2.json}"
  data_root="${ICL_DATA_ROOT:-$vic_root/stage1/data}"
  stage1_checkpoint="${STAGE1_CHECKPOINT:-<STAGE1_CHECKPOINT>}"
  base_args+=(--base_checkpoint "$stage1_checkpoint")
  required=("$metadata" "$kiwi" "$stage1_checkpoint")
  if [[ "$stage" == 3 ]]; then
    stage2_checkpoint="${STAGE2_CHECKPOINT:-<STAGE2_CHECKPOINT>}"
    base_args+=(--base_checkpoint "$stage2_checkpoint")
    required+=("$stage2_checkpoint")
  fi
  if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
    required+=("$RESUME_CHECKPOINT")
  fi
  if [[ "$mode" != dry-run ]]; then
    for path in "${required[@]}"; do
      [[ -s "$path" ]] || { echo "Missing required checkpoint/manifest: $path" >&2; exit 2; }
    done
    "$VICEDIT_PYTHON" scripts/check_icl_data.py --metadata "$metadata" --data-root "$data_root"
    [[ "$mode" != check-only ]] || exit 0
  fi
  data_args=(--icl_metadata_path "$metadata" --icl_video_base_path "$data_root")
fi
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
  [[ "$mode" == dry-run || -s "$RESUME_CHECKPOINT" ]] || {
    echo "Missing resume checkpoint: $RESUME_CHECKPOINT" >&2; exit 2;
  }
  base_args+=(--checkpoint "$RESUME_CHECKPOINT")
fi

if [[ "$mode" == dry-run ]]; then
  # Show a useful command even before pretrained weights have been downloaded.
  models='[["models/Wan-AI/Wan2.2-TI2V-5B/diffusion_pytorch_model-*.safetensors"],"models/Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"]'
else
  models="$("$VICEDIT_PYTHON" - <<'PY'
import json
from pathlib import Path
wan = Path('models/Wan-AI/Wan2.2-TI2V-5B').resolve()
index = json.loads((wan / 'diffusion_pytorch_model.safetensors.index.json').read_text())
print(json.dumps([[str(wan / p) for p in sorted(set(index['weight_map'].values()))], str(wan / 'Wan2.2_VAE.pth')]))
PY
)"
fi
command=("$VICEDIT_PYTHON" -m accelerate.commands.launch
  --main_process_ip "${MASTER_ADDR:-127.0.0.1}" --main_process_port "${MASTER_PORT:-23568}"
  --num_machines "$nodes" --machine_rank "$node_rank" --num_processes "$((nodes * procs))"
  --mixed_precision bf16 --use_deepspeed --zero_stage 3 --zero3_init_flag false
  --zero3_save_16bit_model true --offload_optimizer_device cpu
  --deepspeed_multinode_launcher standard --gradient_accumulation_steps "$grad_accum"
  train.py --stage "$stage" --model_paths "$models" "${data_args[@]}"
  --dataset_repeat 1 --gradient_accumulation_steps "$grad_accum" --save_steps "$save_every"
  --exp_name "stage${stage}" --output_path "$out" "${base_args[@]}" "${training_args[@]}")
if [[ "$mode" == dry-run ]]; then
  echo "Dry run only: checkpoint and media availability have not been validated; model paths are illustrative."
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
"${command[@]}"
if [[ "$mode" == smoke ]]; then
  "$VICEDIT_PYTHON" - "$out/step-1.safetensors" "$kiwi" <<'PY'
import sys
import torch
from safetensors import safe_open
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
PY
  echo "Smoke checkpoint retained for inspection: $out/step-1.safetensors (not a trained model)."
fi
