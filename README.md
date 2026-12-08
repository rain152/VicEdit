# VicEdit: Learning to Edit Videos from Visual In-Context Examples

> **VicEdit** extends Kiwi-Edit (a Wan2.2-TI2V-5B based instruction-guided video editing system) with a novel **dual-path In-Context Learning (ICL)** architecture, enabling video editing through example pairs (before/after images or videos) rather than relying solely on text instructions.

## Repository contents

This version contains the native diffsynth implementation, training/inference
scripts, regression tests, and reproduction notes. Model weights, training
media/manifests, the local paper PDF, environments, and generated logs are not
committed. The small `stage1/weights.json` and `stage1/public_archives.json`
files describe public download sources and checksums; they contain no weights.

Fetch the published metadata separately before using the data-preparation or
training checks:

```bash
huggingface-cli download YujiWang132/VicEdit-Data --repo-type dataset \
  --include 'metadata/*' --local-dir VicEdit-data
```

Model acquisition and the cluster environment are documented in
[Stage 1 setup](stage1/README.md). Regression tests use a local Qwen
processor/tokenizer, but do not load full pretrained weights:

```bash
source scripts/stage1_env.sh
"$VICEDIT_PYTHON" -m unittest discover -s tests -p 'test_vicedit*.py' -v
```

## Architecture Overview

VicEdit uses a dual-path architecture for combining instruction-based and example-based editing:

```
Vic branch (MASD):
  Q_vis = icl_queries + E_{si/ip/vp}
  MLLM(single image / image pair / video pair + Q_vis) → connector → T_vis

Instruction branch (DCI, ICL mode):
  Q'_inst = Q_inst + MLP_shift(Q_vis)
  MLLM(prompt + Q'_inst) → connector → T_inst

concat([T_vis; T_inst]) + source VAE conditioning → Wan DiT → VAE → Edited Video
```

### Model Components

| Component | Description |
|-----------|-------------|
| **DiT (Diffusion Transformer)** | Wan2.2-TI2V-5B, 30 layers, 3072 dim, 24 heads |
| **VAE** | 3D Causal VAE for video encoding/decoding (z_dim=48) |
| **MLLM Encoder** | Qwen2.5-VL-3B-Instruct with learnable queries and connectors |
| **Source Embedder** | Conv3D: VAE latents → DiT space, for source video conditioning |
| **Flow Match Scheduler** | Flow matching scheduler with sigma shift |

### Paper-aligned MASD + DCI

`Q_vis = Q_base + E_m`, with independent SI/IP/VP offsets. DCI uses
`Q'_inst = Q_inst + MLP_shift(Q_vis)` and concatenates `[T_vis; T_inst]`.
Training and inference use one canonical pipeline, `wan_video_icl.py`.

See [paper alignment and local usage](PAPER_ALIGNMENT.md) for input formats,
checkpoint overlays, tests, and remaining reproduction boundaries.

## Project Structure

```
VicEdit/
├── train.py                    # Only training entry: --stage 1 / 2 / 3
├── infer_icl_v2.py             # ICL inference (single / batch CSV / multi-GPU)
├── diffusers_demo.py           # Diffusers-format inference demo
├── test_openve.py              # OpenVE benchmark batch testing
│
├── scripts/                    # Training launch and preparation
│   ├── train.sh                # Only launcher: --stage 1 / 2 / 3
│   ├── check_icl_data.py        # ICL media preflight
│   ├── stage1_check.py         # Instruction-data and weight preflight
│   └── ...                    # Environment / data / weight preparation
│
├── diffsynth/                  # Core framework library
│   ├── configs/                # Model configuration and download management
│   ├── data/                   # Video data utilities
│   ├── lora/                   # General LoRA loader
│   ├── models/                 # Model definitions
│   │   ├── mllm_encoder.py     # ★ Core: QwenVLMLLMEncoder (dual-path ICL encoder)
│   │   ├── model_manager.py    # Model loading management
│   │   ├── wan_video_dit.py    # Wan DiT model (WanModel)
│   │   ├── wan_video_vae.py    # Wan Video VAE (3D Causal VAE)
│   │   └── ...                 # Qwen VL model definitions, utilities
│   ├── pipelines/              # Inference pipelines
│   │   ├── wan_video_icl.py    # Only pipeline: instruction + MASD/DCI editing
│   │   └── vicedit_units.py    # Visual / instruction conditioning
│   ├── schedulers/             # Flow Match / DDIM / Continuous ODE
│   ├── trainers/               # UnifiedDataset, DiffusionTrainingModule, MixDataloader
│   └── vram_management/        # Gradient checkpointing, AutoWrappedLinear
│
├── utils/convert_diffusers/    # Convert to HuggingFace Diffusers format
│   ├── convert_weights.py      # Weight conversion script
│   ├── pipeline_kiwi_edit.py   # Diffusers-compatible pipeline
│   ├── mllm_encoder.py         # Diffusers-compatible MLLM encoder
│   └── README.md               # Conversion and upload guide
```

## Quick Start

### Environment Setup

```bash
pip install torch diffusers transformers accelerate deepspeed safetensors \
            einops pillow tqdm wandb decord imageio peft flash-attn --no-build-isolation
```

### Download Base Models

```bash
# Download Wan2.2-TI2V-5B base model
huggingface-cli download Wan-AI/Wan2.2-TI2V-5B --local-dir ./models/Wan-AI/Wan2.2-TI2V-5B

# Download Qwen2.5-VL-3B-Instruct
huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct --local-dir ./models/Qwen2.5-VL-3B-Instruct
```

## Training

There is one training implementation (`train.py`) and one launcher
(`scripts/train.sh`). Select the paper stage with `--stage`; stages are a
progressive training recipe, not separate code versions. Historical `v2` /
`try` training files and forwarding launchers have been removed (recoverable
from Git). Existing model weights, datasets, and checkpoints are unchanged.

Stage 1 trains only DiT; Stage 2 trains MASD/DCI/context modules + MLLM
language LoRA64; Stage 3 also trains DiT LoRA32. See Appendix D.1 in the
local paper. All stages default to LR `1e-5`; epochs are 2/4/4.

Stage 1 data and initialization: [Stage 1 training guide](stage1/README.md).
Stage 2/3 paths, preflight, and checkpoint chaining:
[Paper alignment and training entry point](PAPER_ALIGNMENT.md#training-entry-point-and-freezing-policy).

```bash
bash scripts/train.sh --stage 1 --check-only
bash scripts/train.sh --stage 2 --dry-run
bash scripts/train.sh --stage 3 --dry-run
```

These commands do not launch training. Configure real Stage 1/2 checkpoints
and the complete ICL media root before using the training launchers.

The final joint-training stage is launched with:

```bash
STAGE1_CHECKPOINT=/path/to/stage1.safetensors \
STAGE2_CHECKPOINT=/path/to/stage2.safetensors \
ICL_DATA_ROOT=/path/to/complete-data-root \
NPROC_PER_NODE=8 \
bash scripts/train.sh --stage 3
```

Use the same command with `--check-only` to validate the prerequisite
checkpoints and media without starting training. Use `--stage 2` first if
you have only a Stage 1 checkpoint. Optional training arguments such as
`--num_epochs 1` are forwarded to `train.py`; `python train.py --help` lists
the full options. For a customized Accelerate launch, always pass `--stage`.

### Dataset Format

ICL training data is loaded from `VicEdit-data/metadata/icl_train_stage2.json`
(override with `ICL_METADATA`) with three task types:

| Task Type | ICL Example Format | Description |
|-----------|-------------------|-------------|
| `icl_pairs` | before/after image pair | Image editing pairs as examples |
| `icl_single` | single target image | Single after image as example |
| `openve_icl` | before/after video pair | Full video sequence pairs from OpenVE-3M |

## Inference

### Using training framework (diffsynth)

```bash
# Single sample mode
python infer_icl_v2.py \
    --base_ckpt ckpt/kiwi_edit_instruct_720p.safetensors \
    --base_ckpt /path/to/stage1.safetensors \
    --base_ckpt /path/to/stage2.safetensors \
    --ckpt /path/to/stage3.safetensors \
    --src_video /path/to/source.mp4 \
    --prompt "edit instruction" \
    --icl_src /path/to/before.jpg \
    --icl_tgt /path/to/after.jpg \
    --output output.mp4 \
    --num_frames 81 --num_inference_steps 50 --seed 42

# Batch benchmark mode
python infer_icl_v2.py \
    --base_ckpt ckpt/kiwi_edit_instruct_720p.safetensors \
    --base_ckpt /path/to/stage1.safetensors \
    --base_ckpt /path/to/stage2.safetensors \
    --ckpt /path/to/stage3.safetensors \
    --bench_csv ../Data/Bench/icl_bench.csv \
    --output_dir ./infer_results \
    --start_idx 0 --end_idx 100 \
    --types background_change,global_style

# Multi-GPU parallel inference
CUDA_VISIBLE_DEVICES=0,1,2,3 python infer_icl_v2.py --ckpt ... --bench_csv ...
```

Key parameters:
- `--num_frames`: 81 (default)
- `--num_inference_steps`: 50
- `--cfg_scale`: 5.0
- `--denoising_strength`: 1.0
- `--tiled`: enables tiled VAE encoding/decoding (saves VRAM)

### Using Diffusers format

The following is the legacy conversion path. It does **not** preserve the new MASD/DCI implementation; do not use it for three-modality VicEdit reproduction:

```bash
# Convert weights to diffusers format
cd utils/convert_diffusers
python convert_weights.py \
    --ckpt_path /path/to/legacy-checkpoint.safetensors \
    --base_model_id ../../models/Wan-AI/Wan2.2-TI2V-5B \
    --output_dir ./vic-edit-5b-diffusers \
    --mllm_model ../../models/Qwen2.5-VL-3B-Instruct

# Run inference with diffusers
python diffusers_demo.py \
    --model_path ./vic-edit-5b-diffusers \
    --video_path /path/to/source.mp4 \
    --prompt "Make the sky sunset orange" \
    --save_path output.mp4
```

## Upload to HuggingFace Hub

```bash
# 1. Login
huggingface-cli login

# 2. Upload the converted model
huggingface-cli upload your-username/vic-edit-5b ./vic-edit-5b-diffusers .

# 3. Load from Hub
# pipe = DiffusionPipeline.from_pretrained("your-username/vic-edit-5b", trust_remote_code=True)
```

**Important**: Always upload the entire folder (including `processor/`). Do NOT use `pipe.push_to_hub()` as it may miss non-standard subdirectories.

## Key Innovations

1. **In-Context Learning for Video Editing**: Pioneers the application of ICL paradigm to video editing, conveying editing intent through example pairs (images or videos) instead of text instructions alone.

2. **Dual-Path Architecture**: Path A handles instruction understanding (preserving Kiwi-Edit capabilities), while Path B extracts editing patterns from examples—two complementary paths working together.

3. **Multi-Modal ICL Examples**:
   - `icl_pairs`: image pairs (before/after)
   - `icl_single`: single target image
   - `openve_icl`: video pairs (full frame sequences)

4. **MASD + DCI**: Modality-specific query offsets, a query-parameter-based instruction shift, and concatenated visual/instruction context.

5. **Progressive Training Strategy**: Stage 1 builds foundation → Stage 2 trains ICL modules (DiT frozen) → Stage 3 joint DiT fine-tuning with LoRA.

6. **VRAM Management**: Custom `AutoWrappedLinear` with dynamic GPU memory management for efficient large-model training.

7. **Diffusers conversion boundary**: The legacy converter has not been ported to the new MASD/DCI parameters; use the native diffsynth path for this implementation.

## Citation

If you use VicEdit in your research, please cite:

```bibtex
@misc{vicedit2025,
  title={VicEdit: In-Context Learning for Video Editing},
  author={VicEdit Contributors},
  year={2025},
}
```

## License

This project is released for research purposes. See the license files of the base models (Wan2.2-TI2V-5B, Qwen2.5-VL-3B) for their respective terms.
