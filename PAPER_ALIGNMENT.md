# Vic Branch Alignment with the Paper

Based on Section 3.3 on pages 5-6 and Appendix D.1 on page 20 of the local
`VicEdit.pdf`. This alignment covers the native `diffsynth` implementation,
not trained weights or a complete reproduction of the results.

## Inputs and Queries

| Modality | `icl_example` | `icl_modality` | Vic branch input |
|---|---|---|---|
| Single image (SI) | `PIL.Image` or an image path | `si` | Only the reference image; no source-video first frame is added |
| Image pair (IP) | `(before_image, after_image)` | `ip` | Two images |
| Video pair (VP) | `(before_frames, after_frames)` or two video paths | `vp` | Two actual video inputs, uniformly sampled up to `mllm_max_frame` |

If the modality is omitted, it is inferred from the reference structure.
An explicit modality that conflicts with the data raises an error rather
than silently falling back. Legacy single-image representations
`(None, image)` and `(image, None)` remain supported; incomplete video pairs
are rejected.

```python
pipe(prompt=prompt, src_video=source_frames, source_input=source_frames,
     icl_example=reference_image, icl_modality="si")
pipe(prompt=prompt, src_video=source_frames, source_input=source_frames,
     icl_example=(before, after), icl_modality="ip")  # Use "vp" for video pairs.
```

```text
Q_base     = mllm.icl_queries.q
E_m        = mllm.icl_modality_embeddings.{si,ip,vp}.q
Q_vis      = Q_base + E_m
Q_inst     = mllm.icl_instruction_queries.q
Delta_inst = mllm.icl_query_modulator(Q_vis)
Q'_inst    = Q_inst + Delta_inst
T_dual     = concat(T_vis, T_inst)
```

Each query bank defaults to 512 queries, with a hidden size of 2048 for
Qwen2.5-VL-3B. The three modalities do not each use a single token or fully
independent query banks. The ICL instruction branch takes text and modulated
queries; the source video separately conditions the DiT through the VAE and
source embedder. Without ICL, Kiwi's source-image/video plus instruction path
is preserved.

Query features are extracted at the actual `<|object_ref_start|>` positions,
excluding chat-ending tokens. Only the final layer of `MLP_shift` is
zero-initialized so that its hidden layer can learn. Training and inference
use only `wan_video_icl.py` and `VicEditMLLMEmbedder`; historical pipelines
have been removed. The old gating, mean-content modulation, and logic that
dropped reference tokens when sequence lengths differed are no longer used.

## Training Entry Point and Freezing Policy

| Stage | Trainable | Frozen |
|---|---|---|
| 1 | Full DiT | MLLM, queries, connectors, existing Kiwi MLLM LoRA, VAE/source embedder |
| 2 | MASD/DCI, ICL instruction queries, both connectors, MLLM language LoRA64 | DiT, pretrained MLLM language/vision weights, VAE/source embedder |
| 3 | Context modules, MLLM language LoRA64, DiT LoRA32 | Both backbones, vision encoder, VAE/source embedder |

There is one Python training entry point, `train.py`, and one launcher,
`scripts/train.sh`. Select the stage with `--stage 1/2/3`. Historical training
files and compatibility wrappers have been removed but remain recoverable
from Git; stages are not separate code versions. Stage 1 runs for 2 epochs,
and Stages 2/3 run for 4 epochs, all with a default learning rate of `1e-5`.
Stage 3 follows the LoRA recipe in Appendix D.1. Full-scale multi-GPU training
and peak memory usage have not been measured.

```bash
# Show commands only; do not train or validate data/weight completeness.
bash scripts/train.sh --stage 2 --dry-run
bash scripts/train.sh --stage 3 --dry-run

# Check prerequisite checkpoints and all reference media; do not download or train.
STAGE1_CHECKPOINT=/path/to/stage1.safetensors \
ICL_DATA_ROOT=/path/to/data-root \
bash scripts/train.sh --stage 2 --check-only

# Stage 2
STAGE1_CHECKPOINT=/path/to/stage1.safetensors \
ICL_DATA_ROOT=/path/to/data-root NPROC_PER_NODE=8 \
bash scripts/train.sh --stage 2

# Stage 3
STAGE1_CHECKPOINT=/path/to/stage1.safetensors \
STAGE2_CHECKPOINT=/path/to/stage2.safetensors \
ICL_DATA_ROOT=/path/to/data-root NPROC_PER_NODE=8 \
bash scripts/train.sh --stage 3
```

For multi-node training, set `NUM_MACHINES`, `MACHINE_RANK`, `MASTER_ADDR`, and
`MASTER_PORT`. All nodes must use the same `OUTPUT_PATH`; Stage 1 may instead
use a shared `STAGE1_RUN_ID`. Override paths with `ICL_METADATA`,
`KIWI_CHECKPOINT`, `OUTPUT_PATH`, and `RESUME_CHECKPOINT`. The launcher runs in
the foreground by default and does not automatically start a background job.
`ICL_ENTRYPOINT` can no longer select historical versions. Additional training
arguments are passed directly to `train.py`, for example:
`bash scripts/train.sh --stage 3 --num_epochs 1`.

The data root must contain both the videos referenced by the manifest and the
images under `icl_examples/ICL_single_image` and `icl_examples/ICL_pairs`.
Preflight checks only verify that files exist and are non-empty; they do not
decode every frame or fill in missing data.

**Remaining training alignment limits:** The original `MixDataloader`
single-sample mixing and gradient accumulation are preserved. Each per-GPU
microbatch is not guaranteed to contain SI/IP/VP simultaneously. The paper's
strict within-batch mixing and 16-GPU ZeRO-3 training still require separate
validation. The published manifest contains 59,999 SI + 99,907 IP + 40,070 VP
= 199,976 records, rather than the 200,070 reported in the appendix. The
missing 94 records have not been fabricated.

## Weight Compatibility and Inference

Kiwi remains the initialization; no trained Vic weights are generated or
claimed. Missing new query banks are initialized from Kiwi video queries.
Legacy ICL checkpoints without modality offsets trigger a warning and use
zero offsets for compatibility. Restoring a new Vic checkpoint does not
overwrite its learned ICL queries.

Checkpoints save only trainable parameters. The underlying DiT/source embedder
requires the initialization chain: Kiwi -> Stage 1 -> Stage 2 -> Stage 3
(if available). For training, repeat `--base_checkpoint` before `--checkpoint`;
for inference, repeat `--base_ckpt` before `--ckpt`. MLLM/DiT LoRA is merged
only once, after the complete checkpoint overlay chain has been combined.
After LoRA injection, full DiT parameters are also mapped to the correct
`base_layer`.

```bash
source scripts/stage1_env.sh
"$VICEDIT_PYTHON" infer_icl_v2.py \
  --base_ckpt ckpt/kiwi_edit_instruct_720p.safetensors \
  --base_ckpt /path/to/stage1.safetensors \
  --ckpt /path/to/stage2.safetensors \
  --src_video /path/to/source.mp4 --prompt "Apply this appearance" \
  --icl_src /path/to/reference.webp --icl_modality si --output /path/to/output.mp4
```

For IP, use `--icl_src before.webp --icl_tgt after.webp --icl_modality ip`.
For VP, provide two video paths and `--icl_modality vp`. Inference also passes
the source video as DiT conditioning.

`utils/convert_diffusers` remains the legacy conversion path and has not been
ported to the new MASD/DCI parameters. Do not claim that exports through this
path preserve the three-modality capability of this implementation.

## Validation

```bash
source scripts/stage1_env.sh
"$VICEDIT_PYTHON" -m unittest discover -s tests -p 'test_vicedit*.py' -v
```

Tests cover actual vision preprocessing, routing, modality offsets, query
positions, DCI, fusion, gradients, checkpoint restoration, Stage 1 freezing,
and both MLLM and DiT LoRA loading. A randomly initialized, reduced-size real
Qwen2.5-VL model also runs forward/backward tests for all three modalities.
The unified training entry point is tested for all stage defaults, dataset
routing, the four-checkpoint overlay chain, and dry runs without model files.
The 4-query banks and hidden sizes of 8/32 used in tests are not production
settings. Full Wan video generation, production training, and multi-GPU
ZeRO-3 have not been run.
