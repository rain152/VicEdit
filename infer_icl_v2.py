"""
infer_icl_v2.py — ICL Video Edit Inference Script (Benchmark Batch Mode)

Usage:
    # Batch mode: run all rows from CSV
    python infer_icl_v2.py \
        --base_ckpt ckpt/kiwi_edit_instruct_720p.safetensors \
        --base_ckpt /path/to/stage1.safetensors \
        --base_ckpt /path/to/stage2.safetensors \
        --ckpt /path/to/stage3.safetensors \
        --bench_csv ../Data/Bench/icl_bench.csv \
        --output_dir ./infer_results \
        --start_idx 0 --end_idx 5

    # Filter by type
    python infer_icl_v2.py ... --types background_change,global_style

    # Single-sample mode (original interface)
    python infer_icl_v2.py \
        --base_ckpt ckpt/kiwi_edit_instruct_720p.safetensors \
        --base_ckpt /path/to/stage1.safetensors \
        --base_ckpt /path/to/stage2.safetensors \
        --ckpt /path/to/stage3.safetensors \
        --src_video /path/to/source.mp4 \
        --prompt "edit instruction" \
        --icl_src /path/to/before.jpg \
        --icl_tgt /path/to/after.jpg \
        --output output.mp4
"""

import os
import sys
import csv
import json
import time
import torch
import argparse
from PIL import Image
import imageio
from tqdm import tqdm
from diffsynth.pipelines.wan_video_icl import WanVideoPipeline

# ---- Multiprocessing helpers for multi-GPU ----
import multiprocessing as mp

# Processes per GPU (1 runs sequentially to avoid OOM; 2 can improve throughput).
TASKS_PER_GPU = 1
# GPU pool size (use all visible GPUs by default).
NUM_GPUS = torch.cuda.device_count() if torch.cuda.is_available() else 1


# =============================================================================
#  Argument Parsing
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="ICL Video Edit Inference")

    # === Model & Checkpoint ===
    parser.add_argument("--ckpt", type=str, required=True,
                        help="Trained checkpoint path")
    parser.add_argument("--base_model_dir", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
    parser.add_argument("--base_ckpt", action="append", default=None,
                        help="Initialization overlays (repeat for Kiwi, Stage 1, and Stage 2 as needed).")
    parser.add_argument("--mllm_model", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models/Qwen2.5-VL-3B-Instruct"))

    # --- Batch mode (CSV) ---
    parser.add_argument("--bench_csv", type=str,
                        default="",
                        help="Path to benchmark CSV file")
    parser.add_argument("--output_dir", type=str,
                        default="./infer_icl_bench_results",
                        help="Output directory for batch results")
    parser.add_argument("--start_idx", type=int, default=0,
                        help="Start row index in CSV (0-based)")
    parser.add_argument("--end_idx", type=int, default=-1,
                        help="End row index (exclusive), -1 = all")
    parser.add_argument("--types", type=str, default=None,
                        help="Comma-separated filter: background_change,local_add,...")

    # --- Single mode ---
    parser.add_argument("--src_video", type=str, default=None)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--icl_src", type=str, default=None)
    parser.add_argument("--icl_tgt", type=str, default=None)
    parser.add_argument("--icl_modality", choices=("si", "ip", "vp"), default=None,
                        help="Reference modality; inferred from the input when omitted.")
    parser.add_argument("--output", type=str, default="./output_infer.mp4")

    # === Generation config ===
    parser.add_argument("--num_frames", type=int, default=81)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--cfg_scale", type=float, default=5.0)
    parser.add_argument("--denoising_strength", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tiled", action="store_true", default=True)

    return parser.parse_args()


# =============================================================================
#  I/O Utilities
# =============================================================================

def load_video_frames(video_path, num_frames=81):
    """Load video frames as list of PIL Images."""
    reader = imageio.get_reader(video_path)
    total = int(reader.count_frames())
    n = min(num_frames, total)
    while n > 1 and n % 4 != 1:
        n -= 1
    indices = [int(i * (total - 1) / (n - 1)) for i in range(n)] if n > 1 else [0]
    frames = []
    for idx in indices:
        frame = reader.get_data(idx)
        frames.append(Image.fromarray(frame).convert("RGB"))
    reader.close()
    return frames


def load_image(path):
    """Load single PIL Image."""
    return Image.open(path).convert("RGB")


def save_output(output_frames, output_path):
    """Save tensor output to mp4 file."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    if isinstance(output_frames, torch.Tensor):
        out = ((output_frames[0].permute(1, 2, 3, 0).cpu().float().clamp(-1, 1) + 1) / 2 * 255)
        out = out.byte().numpy()  # [T, H, W, C]
        frame_list = [Image.fromarray(out[t]) for t in range(out.shape[0])]
    else:
        frame_list = output_frames

    writer = imageio.get_writer(output_path, fps=8, quality=9)
    for frame in frame_list:
        writer.append_data(frame)
    writer.close()


# =============================================================================
#  Model Loading
# =============================================================================

def build_pipeline(args):
    """Build pipeline + load base models + load trained ckpt."""
    from diffsynth.utils import ModelConfig
    device = "cuda"
    base_dir = os.path.join(args.base_model_dir, "Wan-AI/Wan2.2-TI2V-5B")

    # Pass explicit file paths to avoid missing architecture_dict in the HuggingfaceFolder detector.
    dit_files = sorted([
        os.path.join(base_dir, f)
        for f in os.listdir(base_dir)
        if f.startswith("diffusion_pytorch_model-") and
           "bf16" not in f and "index" not in f and f.endswith(".safetensors")
    ])
    vae_path = os.path.join(base_dir, "Wan2.2_VAE.pth")

    model_configs = [
        ModelConfig(
            model_id="Wan-AI/Wan2.2-TI2V-5B",
            origin_file_pattern="diffusion_pytorch_model*.safetensors",
            path=dit_files,
        ),
        ModelConfig(
            model_id="Wan-AI/Wan2.2-TI2V-5B",
            origin_file_pattern="Wan2.2_VAE.pth",
            path=vae_path,
        ),
    ]

    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=model_configs,
        mllm_model=args.mllm_model,
        num_image_queries=256, num_video_queries=512, num_icl_queries=512,
        max_object_token=768,
        mllm_max_frame=16, mllm_max_pixels_per_frame=512*512,
        mllm_gradient_checkpointing=False,
    )
    _load_checkpoint(pipe, args.ckpt, device, args.base_ckpt)
    return pipe


@torch.no_grad()
def _load_checkpoint(pipe, ckpt_path, device, base_ckpt_paths=None):
    """Overlay saved trainable parameters, then merge both MLLM and DiT LoRA once."""
    from safetensors.torch import load_file
    from diffsynth.lora import GeneralLoRALoader
    import warnings

    paths = ([base_ckpt_paths] if isinstance(base_ckpt_paths, str) else list(base_ckpt_paths or []))
    state = {}
    for path in paths + [ckpt_path]:
        loaded = load_file(path, device="cpu")
        # ModelLogger may save either pipeline keys or keys prefixed with pipe.
        state.update({key.removeprefix("pipe."): value for key, value in loaded.items()})
        print(f"[Ckpt] Loaded overlay {path}: {len(loaded)} tensors")

    lora_state = {key: value for key, value in state.items() if ".lora_" in key}
    full_state = {
        key.replace(".base_layer.", "."): value
        for key, value in state.items() if ".lora_" not in key
    }
    result = pipe.load_state_dict(full_state, strict=False)
    if result.unexpected_keys:
        raise ValueError(f"Unknown checkpoint parameters: {result.unexpected_keys[:10]}")

    name_map, _ = GeneralLoRALoader().get_name_dict(lora_state)
    for name, (b_key, a_key) in name_map.items():
        if a_key not in lora_state:
            raise ValueError(f"Missing LoRA A matrix for {name}")
        module = pipe.get_submodule(name)
        if not hasattr(module, "weight"):
            raise ValueError(f"LoRA target has no weight: {name}")
        # Training uses lora_alpha == rank, so the adapter scale is 1.
        delta = lora_state[b_key].to(device=device, dtype=torch.float32) @ lora_state[a_key].to(device=device, dtype=torch.float32)
        if delta.shape != module.weight.shape:
            raise ValueError(f"LoRA shape mismatch for {name}: {delta.shape} vs {module.weight.shape}")
        module.weight.add_(delta.to(module.weight))
    a_count = sum(".lora_A." in key for key in lora_state)
    if a_count != len(name_map):
        raise ValueError("Checkpoint contains unpaired LoRA matrices.")
    if not all(f"mllm.icl_modality_embeddings.{m}.q" in state for m in ("si", "ip", "vp")):
        warnings.warn("This checkpoint has no trained three-modality MASD offsets; VicEdit requires Stage 2/3 training.")
    print(f"[Ckpt] Applied {len(full_state)} parameters and {len(name_map)} LoRA layers")
    pipe.eval()


# =============================================================================
#  ICL Example Resolution (handles video/image/single modes)
# =============================================================================

def resolve_icl_example(icl_src_str, icl_tgt_str):
    """SI returns one image; IP/VP return a complete before/after pair."""
    before_path = str(icl_src_str or "").strip()
    after_path = str(icl_tgt_str or "").strip()
    if not before_path and not after_path:
        return None
    video_extensions = (".mp4", ".avi", ".mov", ".webm", ".mkv")
    before_video = before_path.lower().endswith(video_extensions)
    after_video = after_path.lower().endswith(video_extensions)
    if before_video or after_video:
        if not (before_video and after_video):
            raise ValueError("Video-pair guidance requires both before and after videos.")
        return load_video_frames(before_path), load_video_frames(after_path)
    if not before_path or not after_path:
        return load_image(before_path or after_path)
    return load_image(before_path), load_image(after_path)


# =============================================================================
#  Single-sample inference
# =============================================================================

@torch.no_grad()
def run_single(pipe, args):
    """Original single-sample mode."""
    torch.manual_seed(args.seed)
    src_video = load_video_frames(args.src_video, args.num_frames)

    icl_example = resolve_icl_example(args.icl_src, args.icl_tgt)
    h, w = src_video[0].size[1], src_video[0].size[0]
    h, w = (h // 16) * 16, (w // 16) * 16

    print(f"Inference: {args.prompt} | {w}x{h} | {len(src_video)}fr | "
          f"ICL={'yes' if icl_example else 'no'}")

    result = pipe(
        prompt=args.prompt, src_video=src_video,
        source_input=src_video,
        icl_example=icl_example,
        icl_modality=args.icl_modality,
        denoising_strength=args.denoising_strength, seed=args.seed,
        height=h, width=w, num_frames=len(src_video),
        cfg_scale=args.cfg_scale, num_inference_steps=args.num_inference_steps,
        sigma_shift=5.0, tiled=args.tiled, progress_bar_cmd=tqdm,
    )
    save_output(result, args.output)
    print(f"Done -> {os.path.abspath(args.output)}")


# =============================================================================
#  Batch benchmark inference — Multi-GPU parallel
# =============================================================================

def _worker_task(args_dict):
    """
    Worker function for each process.
    args_dict contains: index, gpu_id, row_dict, gpus_per_task, global_args_dict
    """
    import torch as _torch
    import imageio as _imageio

    idx = args_dict["index"]
    gpu_id = args_dict["gpu_id"]
    row = args_dict["row"]
    global_args = args_dict["global_args"]

    # Pin this process to the assigned GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    _torch.cuda.set_device(0)  # visible device is now cuda:0

    etype = row["edited_type"]
    prompt = row["prompt"]
    src_path = row["original_video"]

    type_dir = os.path.join(global_args["output_dir"], etype)
    os.makedirs(type_dir, exist_ok=True)
    out_path = os.path.join(type_dir, f"{idx:04d}.mp4")

    # Skip if already done
    if os.path.exists(out_path):
        return {"idx": idx, "status": "skipped", "path": out_path}

    sample_seed = global_args["seed"] + idx
    _torch.manual_seed(sample_seed)

    try:
        # Build a *fresh pipeline* on this GPU
        from diffsynth.utils import ModelConfig
        device = "cuda:0"
        base_dir = os.path.join(global_args["base_model_dir"], "Wan-AI/Wan2.2-TI2V-5B")

        dit_files = sorted([
            os.path.join(base_dir, f)
            for f in os.listdir(base_dir)
            if f.startswith("diffusion_pytorch_model-") and
               "bf16" not in f and "index" not in f and f.endswith(".safetensors")
        ])
        vae_path = os.path.join(base_dir, "Wan2.2_VAE.pth")

        model_configs = [
            ModelConfig(
                model_id="Wan-AI/Wan2.2-TI2V-5B",
                origin_file_pattern="diffusion_pytorch_model*.safetensors",
                path=dit_files,
            ),
            ModelConfig(
                model_id="Wan-AI/Wan2.2-TI2V-5B",
                origin_file_pattern="Wan2.2_VAE.pth",
                path=vae_path,
            ),
        ]

        pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=_torch.bfloat16,
            device=device,
            model_configs=model_configs,
            mllm_model=global_args["mllm_model"],
            num_image_queries=256, num_video_queries=512, num_icl_queries=512,
            max_object_token=768,
            mllm_max_frame=16, mllm_max_pixels_per_frame=512*512,
            mllm_gradient_checkpointing=False,
        )
        _load_checkpoint(pipe, global_args["ckpt"], device, global_args["base_ckpt"])

        with _torch.no_grad():
            src_video = load_video_frames(src_path, global_args["num_frames"])

            icl_example = resolve_icl_example(row["icl_src"], row["icl_tgt"])

            h, w = src_video[0].size[1], src_video[0].size[0]
            h, w = (h // 16) * 16, (w // 16) * 16

            result = pipe(
                prompt=prompt, src_video=src_video,
                source_input=src_video,
                icl_example=icl_example,
                icl_modality=global_args["icl_modality"],
                denoising_strength=_torch.float32(global_args["denoising_strength"]),
                seed=sample_seed,
                height=h, width=w, num_frames=len(src_video),
                cfg_scale=_torch.float32(global_args["cfg_scale"]),
                num_inference_steps=global_args["num_inference_steps"],
                sigma_shift=5.0, tiled=global_args["tiled"],
                progress_bar_cmd=tqdm,
            )

            save_output(result, out_path)

        del pipe
        _torch.cuda.empty_cache()
        return {"idx": idx, "status": "ok", "path": out_path}

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"idx": idx, "status": "error", "error": str(e), "type": etype}


@torch.no_grad()
def run_batch(pipe, args):
    """Batch mode: dispatch rows to N GPUs in parallel."""
    rows = _read_csv(args.bench_csv)

    if args.types:
        allowed = set(t.strip() for t in args.types.split(","))
        rows = [r for r in rows if r["edited_type"] in allowed]

    start = max(0, args.start_idx)
    end = min(len(rows), args.end_idx) if args.end_idx > 0 else len(rows)
    rows = rows[start:end]

    print(f"\n{'='*60}")
    print(f"Multi-GPU Batch: {len(rows)} samples, {NUM_GPUS} GPUs")
    print(f"Output: {os.path.abspath(args.output_dir)}")
    print(f"{'='*60}\n")

    os.makedirs(args.output_dir, exist_ok=True)

    # Build task list with round-robin GPU assignment
    tasks = []
    for i, row in enumerate(rows):
        gpu_id = i % NUM_GPUS
        tasks.append({
            "index": start + i,
            "gpu_id": gpu_id,
            "row": row,
            "global_args": vars(args),  # convert Namespace to dict for pickling
        })

    # Use spawn context + Pool (spawn required for CUDA multiprocessing)
    ctx = mp.get_context("spawn")
    results = []
    with ctx.Pool(processes=NUM_GPUS) as pool:
        for r in tqdm(pool.imap_unordered(_worker_task, tasks), total=len(tasks), desc="Batch"):
            results.append(r)

    # Summary
    ok = sum(1 for r in results if r["status"] == "ok")
    skipped = sum(1 for r in results if r["status"] == "skipped")
    errors = [r for r in results if r["status"] == "error"]
    print(f"\n{'='*60}")
    print(f"DONE: {ok} ok, {skipped} skipped, {len(errors)} errors")
    if errors:
        log_path = os.path.join(args.output_dir, "error_log.json")
        with open(log_path, "w") as f:
            json.dump(errors, f, indent=2, ensure_ascii=False)
        print(f"Errors logged: {log_path}")


def _read_csv(path):
    """Read benchmark CSV into list of dicts."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    print(f"[CSV] Loaded {len(rows)} rows from {path}")

    # Print type distribution
    from collections import Counter
    dist = Counter(r["edited_type"] for r in rows)
    print(f"[CSV] Types: {dict(dist)}")

    return rows


# =============================================================================
#  Main
# =============================================================================

def main():
    args = parse_args()

    if args.bench_csv is None and args.src_video is None:
        print("ERROR: Must provide either --bench_csv (batch) or --src_video (single)")
        sys.exit(1)

    # Build & load model once
    print("Building pipeline ...")
    pipe = build_pipeline(args)
    print("Pipeline ready.\n")

    if args.bench_csv:
        run_batch(pipe, args)
    else:
        run_single(pipe, args)


if __name__ == "__main__":
    main()
