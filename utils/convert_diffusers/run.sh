#!/bin/bash
# Example: Convert instruction-only checkpoint to diffusers format

python convert_weights.py \
    --ckpt_path /path/to/your_checkpoint.safetensors \
    --base_model_id ./models/Wan-AI/Wan2.2-TI2V-5B \
    --output_dir ./kiwi-edit-5b-diffusers \
    --mllm_model "./models/Qwen2.5-VL-3B-Instruct"
