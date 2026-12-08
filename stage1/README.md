# VicEdit Stage 1: Local Training

Run commands from `/mnt/workspace/wangyuji/VicEdit`. This stage uses the
original instructions and source/target video pairs; it does not read
Stage 2 ICL images, tar archives, or benchmark data.

```bash
bash scripts/train.sh --stage 1 --status                     # Refresh coverage, ready.csv, and missing.csv.
STAGE1_SCOPE=available bash scripts/train.sh --stage 1 --check-only
STAGE1_SCOPE=available bash scripts/train.sh --stage 1        # Use the currently complete sample pairs.
STAGE1_SCOPE=public bash scripts/train.sh --stage 1           # Require all 60,000 public pairs.
bash scripts/train.sh --stage 1                              # Require all 70,000 original pairs across 10 categories.
```

At the start of each run, the selected manifest is frozen in a new
`ckpt/stage1_<scope>_<timestamp>/train.csv`. Data arriving during a download
does not change an experiment that has already started. Use `--status` to
inspect data coverage and `--check-only` for pre-training validation, which
returns a nonzero exit code if data is missing. Add `--hash` to re-read weight
files and verify their SHA-256 checksums. The launcher detects visible GPUs
by default and runs in the foreground; inspecting status or running checks
does not start training. Append `>train.log 2>&1` to capture training logs.

**Data.** The original manifest is
`VicEdit-data/metadata/train_stage1_10types.csv`, from
[VicEdit-Data](https://huggingface.co/datasets/YujiWang132/VicEdit-Data/tree/6cc787bff711e2e69aac9f0f4224335efc824249/metadata),
with SHA-256
`95ebad692e1240ba1bfc94aeaec80e22ac7e241b92f30b0e59698530a870ab37`.
Its 70,000 pairs reference 137,645 distinct MP4 files.

| CSV path prefix | Required pairs | Acquisition |
|---|---:|---|
| `openve3m/` | 30,000 | [OpenVE-3M public archives for six categories](https://huggingface.co/datasets/Lewandofski/OpenVE-3M/tree/d2c134f01c49d22efc2e0d9aefd798772f039a79/videos) |
| `senorita/` | 30,000 | [Señorita](https://huggingface.co/datasets/SENORITADATASET/Senorita/tree/6e2eac59caf6321353d2712e31815fda2ff573cb); download only the local-style, inpainting, and outpainting archives referenced by the manifest |
| `openve3mext/creative_edit/` | 10,000 | The [publisher's note](https://huggingface.co/datasets/Lewandofski/OpenVE-3M/discussions/2) states that these videos are not public. If the original data becomes available, symlink the directory containing `creative_edit/` to `stage1/data/openve3mext` and run `--status` again. |

Public videos are distributed in archives covering the full original
datasets, requiring approximately **2.61 TB of transfers**. The pinned archive
manifest is `stage1/public_archives.json`. The downloader fetches resumable
32 MiB chunks in parallel, verifies the upstream SHA-256 checksum of each
archive, publishes only MP4 files referenced by the CSV into `stage1/data`,
and then removes that group's cache. A full scan requires hundreds of GB to
TB-scale temporary storage. `transfer/extract` is staging space for groups
that have not passed complete verification and is not used for training.
The original Stage 1 CSV is never rewritten. `ready.csv` contains only rows
whose source and target files both exist and are non-empty; this check does
not decode every frame. Benchmark videos are not used to fill training gaps.

```bash
tail -f stage1/logs/data.log                       # A verified group is marked published.
bash scripts/train.sh --stage 1 --status           # Recount public and externally mounted videos.
bash scripts/prepare_stage1_data.sh                # Resume after the previous download exits; a lock prevents duplicate writes.
```

Alternatively, set `STAGE1_DATA_ROOT` to another directory containing the
three prefixes listed above. Use the same setting for checks and training.

**Weights.** Approximately 40.43 GB in total (decimal units). The three DiT
shards and VAE for Wan2.2-TI2V-5B are under
`models/Wan-AI/Wan2.2-TI2V-5B/`; Qwen2.5-VL-3B-Instruct and its processor are
under `models/Qwen2.5-VL-3B-Instruct/`. Instruction editing is initialized from
the Kiwi authors' published
[native 720p instruction-training checkpoint](https://huggingface.co/linyq/wan2.2_ti2v_5b_qwen25vl_3b_stage2_img_vid_720x1280_81f/tree/6c51b191134115ebd78eb65df8ee60388486f0ec),
stored locally as `ckpt/kiwi_edit_instruct_720p.safetensors`, with SHA-256
`fcaf05eaf5d469d1348cbac11e29cf5f2dbdd794c465a2e615889fa4805e0f77`.
Kiwi Stage 2 initializes VicEdit Stage 1; it is not a trained VicEdit model.
It contains DiT, MLLM LoRA, queries, connectors, and the source-video embedder,
for a total of 1,121 initialization tensors. Only the DiT subset is trainable
in the current Stage 1 recipe; the remaining parameters are retained and
frozen. The private file `kiwi_edit_instruct_only_merged.safetensors` named in
the original scripts is not included, so its equivalence to this checkpoint
cannot be verified.

`stage1/weights.json` records each file's upstream revision, size, and SHA-256.
To download weights again, run
`stage1/venv/bin/python scripts/prepare_stage1_weights.py`. Training reads
local files directly and does not implicitly download models.

**Environment and launch settings.** The project environment is
`stage1/venv`, using PyTorch 2.11.0+cu128, Accelerate 1.11.0, and DeepSpeed
0.18.4 from the cluster image, with Transformers pinned to 4.57.1. To set up
a similar node, run `bash scripts/setup_stage1_env.sh`. Following Appendix
D.1, the default recipe updates only the DiT and freezes the MLLM and source
embedder. Settings: up to 81 frames, 360,000 pixels, BF16, ZeRO-3, optimizer
offload to CPU, gradient accumulation of 2, retained but frozen Kiwi LoRA
rank 64, learning rate `1e-5`, and 2 epochs. Each run has a separate output
directory by default; override it with `OUTPUT_PATH`. For multiple nodes,
share `STAGE1_RUN_ID`, `NUM_MACHINES`, `MASTER_ADDR`, and `MASTER_PORT`, and
set each node's `MACHINE_RANK` and `NPROC_PER_NODE`. All nodes must share the
same filesystem paths.

`bash scripts/train.sh --stage 1 --smoke` uses one verified video pair for a
small forward pass, backward pass, optimizer update, and checkpoint readback
at 128x160 resolution with 5 frames. The test checkpoint is retained for
inspection and must not be used as production training initialization.
`--dry-run` only displays the command; it does not check completeness or
create a training directory.

One training step of the historical recipe was verified on a single H20D
(loss 0.3021, 1,121 trainable tensors); see the
[historical smoke log](logs/smoke.log) and
[historical parameter audit](logs/weight_shapes.log). These logs do not
validate the current DiT-only recipe on GPU. CPU regressions verify that all
MLLM parameters, including initialized LoRA adapters, are frozen. Full
training and peak memory usage at the default resolution remain unverified.

New Stage 1 checkpoints save only DiT parameters. Before Stage 2/3 or
inference, load Kiwi initialization first and then overlay the Stage 1
checkpoint; see
[paper alignment and checkpoint overlays](../PAPER_ALIGNMENT.md#weight-compatibility-and-inference).
