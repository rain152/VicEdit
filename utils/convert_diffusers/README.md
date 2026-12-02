# KiwiEdit - Diffusers Integration

Convert models trained with the refvie framework into HuggingFace diffusers format, upload to HuggingFace Hub, and run inference with a simple API.

## Prerequisites

```bash
pip install torch diffusers transformers safetensors huggingface_hub einops pillow tqdm
```

## Step 1: Convert Checkpoint

Convert a refvie-trained checkpoint (with LoRA weights) into diffusers format.

The conversion script **auto-detects** whether the checkpoint is **instruction-only** or **reference-guided**, and produces the correct diffusers structure accordingly.

### Instruction-only model (most common):

```bash
python convert_weights.py \
    --ckpt_path path/to/step-5000.safetensors \
    --base_model_id ./models/Wan-AI/Wan2.2-TI2V-5B \
    --output_dir ./kiwi-edit-5b-diffusers \
    --mllm_model ./models/Qwen2.5-VL-3B-Instruct
```

### Full options:

```bash
python convert_weights.py \
    --ckpt_path path_to_ckpt \
    --base_model_id Wan-AI/Wan2.2-TI2V-5B \
    --base_dit_path path_to_base_dit \
    --base_vae_path path_to_vae \
    --output_dir path_to_output \
    --variant 5B \
    --mllm_model Qwen/Qwen2.5-VL-3B-Instruct \
    --lora_alpha 1.0 \
    --num_image_queries 256 \
    --num_video_queries 512
```

| Argument | Description |
|---|---|
| `--ckpt_path` | Path to refvie checkpoint (`.safetensors` or `.pth`). Supports both full-weight and LoRA-only checkpoints. |
| `--base_model_id` | HuggingFace model ID or local path for base Wan model |
| `--base_dit_path` | Local path to base DiT weights (skips download) |
| `--base_vae_path` | Local path to base VAE weights or directory (auto-detected from `base_model_id` if not provided) |
| `--output_dir` | Output directory for converted model |
| `--variant` | `5B` or `14B` (auto-detected from ckpt_path if omitted) |
| `--mllm_model` | HuggingFace model ID for Qwen VL encoder |
| `--lora_alpha` | LoRA merge strength (default: 1.0) |

### Auto-detection behavior:

The script automatically checks the checkpoint to determine the mode:

- **Instruction-only**: No `ref_vae_condition.*` or `mllm.ref_*` keys in checkpoint.
  - Output does NOT include `ref_embedder` component.
  - Pipeline uses text-only mode (no reference image support).
  - MLLM encoder has `ref_queries` / `ref_connector` commented out.

- **Reference-guided**: Contains `ref_vae_condition.*` weights.
  - Output includes `ref_embedder` component.
  - Pipeline supports `ref_image` parameter for guided editing.

### Conversion steps performed by the script:

1. Load checkpoint and normalize key prefixes (`pipe.` / `dit.`)
2. Detect checkpoint type (full-weight vs LoRA-only) and mode (instruct-only vs ref-guided)
3. Build DiT state dict (merge DiT LoRA if present), convert keys from diffsynth -> diffusers format
4. Extract MLLM custom weights (image/video queries + connector; ref queries only for ref-guided)
5. Download Qwen VL model, merge MLLM LoRA, save to `mllm_encoder/`
6. Save processor assets to `processor/`
7. Extract source conditional embedder weights (and ref embedder if ref-guided)
8. Handle VAE weights (convert `.pth` to safetensors format)
9. Save scheduler config
10. Copy all pipeline code files for `trust_remote_code` loading

### Output structure (instruction-only):

```
kiwi-edit-5b-diffusers/
  model_index.json          # No "ref_embedder" entry for instruct-only
  __init__.py
  pipeline_kiwi_edit.py     # Text-only version (no ref_embedder param)
  mllm_encoder.py           # Text-only version (ref code commented out)
  conditional_embedder.py
  wan_video_vae.py
  transformer/
    config.json
    diffusion_pytorch_model.safetensors
  vae/
    config.json
    diffusion_pytorch_model.safetensors
    wan_video_vae.py
  mllm_encoder/
    config.json
    diffusion_pytorch_model.safetensors   # image_queries + video_queries + connector only
    mllm_encoder.py
  source_embedder/
    config.json
    diffusion_pytorch_model.safetensors
    conditional_embedder.py
  processor/
    qwen_config.json
    tokenizer*.json
    vocab.json
    ...
  scheduler/
    scheduler_config.json
```

## Step 2: Upload to HuggingFace Hub

```bash
huggingface-cli login
huggingface-cli upload your-username/kiwi-edit-5b ./kiwi-edit-5b-diffusers .
```

> **Important**: Always upload the entire folder (including `processor/`). Do NOT use `pipe.push_to_hub()` as it may miss non-standard subdirectories.

## Step 3: Test the Model

### Load from local directory:

```python
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained(
    "./kiwi-edit-5b-diffusers",
    trust_remote_code=True,
    torch_dtype="auto",
)
pipe.to("cuda")

# Load the Qwen VL backbone
pipe.mllm_encoder.load_qwen_model(device="cuda")
```

### Video editing:

```python
from PIL import Image

src_frames = [Image.open(f"frame_{i:04d}.png") for i in range(81)]

result = pipe(
    prompt="Make the sky sunset orange",
    source_video=src_frames,
    height=480,
    width=832,
    num_frames=81,
    num_inference_steps=50,
    seed=42,
)

for i, frame in enumerate(result):
    frame.save(f"output_{i:04d}.png")
```

### Image editing:

```python
src_image = Image.open("source.png").resize((832, 480))

result = pipe(
    prompt="Add sunglasses to the person",
    source_video=[src_image],
    height=480,
    width=832,
    num_frames=1,
    num_inference_steps=50,
    seed=42,
)

result[0].save("edited.png")
```

## Pipeline Parameters

| Parameter | Default | Description |
|---|---|---|
| `prompt` | (required) | Editing instruction |
| `source_video` | `None` | Source frames for MLLM context + VAE conditioning |
| `source_input` | `None` | Separate source for VAE conditioning (falls back to `source_video`) |
| `input_video` | `None` | Input video for video-to-video mode |
| `height` | `480` | Output height (rounded to multiple of 16) |
| `width` | `832` | Output width (rounded to multiple of 16) |
| `num_frames` | `81` | Number of output frames |
| `num_inference_steps` | `50` | Denoising steps |
| `sigma_shift` | `5.0` | Flow matching shift |
| `denoising_strength` | `1.0` | Noise level (1.0 = full, <1.0 for img2img/vid2vid) |
| `seed` | `None` | Random seed |
| `output_type` | `"pil"` | `"pil"` for images, `"latent"` for raw latents |

## Architecture

KiwiEdit uses a custom pipeline built on top of diffusers components:

- **Transformer**: `WanTransformer3DModel` (diffusers native) - DiT backbone
- **VAE**: Custom `VAE` wrapper around VideoVAE38_ - 3D causal VAE
- **MLLM Encoder**: `MLLMEncoder` (custom) - Qwen2.5-VL with learnable queries
- **Source Embedder**: `ConditionalEmbedder` (custom) - Conv3d for source conditioning
- **Scheduler**: `FlowMatchEulerDiscreteScheduler` (diffusers native, with custom step logic)

> For **reference-guided** models, an additional `Ref Embedder` (`ConditionalEmbedder`) component is included.
