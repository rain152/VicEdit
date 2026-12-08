"""
Minimal demo case for kiwi-edit-5b-diffusers pipeline.

Usage:
    # Instruction Only:
    python diffusers_demo.py \
        --video_path ./demo_data/video/source/0005e4ad9f49814db1d3f2296b911abf.mp4 \
        --prompt "Remove the monkey." \
        --save_path output.mp4 --model_path linyq/kiwi-edit-5b-instruct-only-diffusers

    # With reference image:
    python diffusers_demo.py \
        --video_path ./demo_data/video/source/7800630815900c243b81f8ed5acb6a9dd40b47fb18b48373bcf132039ffb0a8d.mp4 \
        --prompt "Add a stack of grey balancing stones on the left side of the monkey." \
        --ref_image ./demo_data/video/reference/reco_replace_088301.jpg \
        --save_path ref_output.mp4 --model_path linyq/kiwi-edit-5b-reference-only-diffusers

"""
# Tips for prompt engineering for different editing tasks: 
#   The more detailed and specific the prompt, the better the model can understand the desired edit. 
#   Here are some enhanced prompt templates for different editing tasks:
task_enhanced_prompt = {
    # Global Style: Focus on temporal stability and motion preservation
    "global_style": [
        "Ensure seamless temporal consistency across all frames of the video.",
        "Retain the original motion, character actions, and camera movements throughout the sequence.",
        "Preserve the video's narrative flow and structural coherence to keep the original intent intact.",
        "Maintain strict frame-by-frame consistency to ensure visual harmony.",
        "Eliminate flickering or abrupt style changes between consecutive frames.",
        "The model must preserve the dynamic interplay of light and shadow from the source footage."
    ],
    
    # Local Change: Focus on spatial anchoring and pose alignment
    "local_change": [
        "Ensure the object maintains the exact same position and pose within the video scene.",
        "The modified element must stay aligned with the subject's original physical orientation.",
        "Keep the same pose and position for the subject throughout the entire video.",
        "The new attire or object must fit the subject's pose and spatial coordinates perfectly.",
        "Maintain the original object's dimensions and perspective during the replacement process."
    ],
    
    # Background Change: Focus on foreground locking and environmental dynamics
    "background_change": [
        "The subject in the foreground must remain perfectly still throughout the video.",
        "The person and any foreground objects should stay static and unchanged.",
        "Ensure the foreground subject remains perfectly still while the background transforms.",
        "Include subtle movements of environmental elements, such as shifting sunlight and shadows.",
        "Transform the background into a dynamic scene without altering the narrative flow of the foreground."
    ],
    
    # Local Remove: Focus on temporal inpainting and background reconstruction
    "local_remove": [
        "The background must be reconstructed with temporal consistency to match the original context.",
        "All other video content must remain entirely unchanged after the object is removed.",
        "Perform the removal using temporally consistent background inpainting techniques.",
        "Ensure the background is inpainted smoothly across all frames to avoid visual artifacts.",
        "The removal of the subject must leave the surrounding environment structurally intact."
    ],
    
    # Local Add: Focus on tracking, lighting adaptation, and physics
    "local_add": [
        "The added object must be perfectly tracked to the specified surface as the camera moves.",
        "Maintain consistent shadows and lighting for the added object across all frames.",
        "All other parts of the video must remain unchanged after the new object is overlaid.",
        "Reflections and shadows must dynamically adapt to the changing light in the environment.",
        "The added subject should exhibit subtle natural movements to enhance realism.",
        "Ensure the object remains fixed relative to its anchor point as the camera pans or zooms."
    ]
}
import os
import argparse
import torch
from PIL import Image
from diffusers import DiffusionPipeline
from diffusers.utils import export_to_video
import glob

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Import the KiwiEditPipeline class manually.
import sys
# Add the current working directory to sys.path so model modules can be found.
sys.path.insert(0, os.getcwd())


def load_video_frames(video_path, max_frames=81, max_pixels=720 * 1280):
    """Load video frames as a list of PIL Images, resized to fit max_pixels."""
    # Prefer decord for speed; fall back to cv2 if decord is unavailable.
    frames = []
    try:
        import decord
        decord.bridge.set_bridge("native")
        vr = decord.VideoReader(video_path)
        total = min(len(vr), max_frames)
        # Uniformly sample up to max_frames frames.
        indices = [int(i * len(vr) / max_frames) for i in range(max_frames)] if len(vr) > max_frames else list(range(len(vr)))
        vr.seek(0)
        raw_frames = vr.get_batch(indices).asnumpy()  # [T, H, W, C] uint8
        for i in range(len(raw_frames)):
            frames.append(Image.fromarray(raw_frames[i]))
    except ImportError:
        import cv2
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, total // max_frames)
        count = 0
        while count < max_frames and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if count % step == 0 or step == 1:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            count += 1
            if count % step != 0 and step > 1:
                continue
        cap.release()

    # Resize to fit within max_pixels while preserving aspect ratio
    out = []
    for img in frames[:max_frames]:
        w, h = img.size
        scale = min(1.0, (max_pixels / (w * h)) ** 0.5)
        if scale < 1.0:
            new_w = int(w * scale) // 16 * 16
            new_h = int(h * scale) // 16 * 16
            img = img.resize((new_w, new_h), Image.LANCZOS)
        out.append(img)
    return out


def main():
    parser = argparse.ArgumentParser(description="Kiwi-Edit diffusers test")
    parser.add_argument("--model_path", type=str, default="linyq/kiwi-edit-5b-instruct-reference-diffusers",
                        help="Path to the diffusers checkpoint directory")
    parser.add_argument("--video_path", type=str, required=True,
                        help="Path to the input video file")
    parser.add_argument("--prompt", type=str, required=True,
                        help="Editing instruction")
    parser.add_argument("--ref_image", type=str, default=None,
                        help="Path to reference image (optional)")
    parser.add_argument("--save_path", type=str, default="./output/test_output.mp4")
    parser.add_argument("--max_frames", type=int, default=65)
    parser.add_argument("--max_pixels", type=int, default=720 * 1280)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()
    # --- 1. Load pipeline with trust_remote_code ---
    # Import the KiwiEditPipeline class manually.
    import sys
    # Add the model directory to sys.path so diffusers can import custom modules.
    model_dir = os.path.abspath(args.model_path)
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    
    # Import the KiwiEditPipeline class explicitly.
    try:
        from pipeline_kiwi_edit import KiwiEditPipeline
        print(f"Successfully imported KiwiEditPipeline from {model_dir}")
    except ImportError as e:
        print(f"Failed to import KiwiEditPipeline: {e}")
        print(f"Please check if pipeline_kiwi_edit.py exists in {model_dir}")
        exit(1)
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    print(f"Loading pipeline from {args.model_path} ...")
    pipe = DiffusionPipeline.from_pretrained(
        model_dir,  # Use an absolute path to avoid relative-path resolution issues.
        trust_remote_code=True,
        local_files_only=True,  # Use local files only; do not download from HuggingFace.
    )
    pipe.to(args.device, dtype=torch.bfloat16)

    # --- 2. Load source video ---
    print(f"Loading video: {args.video_path}")
    source_frames = load_video_frames(args.video_path, args.max_frames, args.max_pixels)
    h, w = source_frames[0].size[1], source_frames[0].size[0]
    print(f"  {len(source_frames)} frames, {w}x{h}")

    # --- 3. Load reference image (optional) ---
    ref_image = None
    if args.ref_image and os.path.exists(args.ref_image):
        ref_image = [Image.open(args.ref_image).convert("RGB")]
        print(f"Using reference image: {args.ref_image}")

    # --- 4. Run inference ---
    print(f"Running inference: \"{args.prompt}\"")

    # Build call arguments (instruction-only mode does not support ref_image).
    call_kwargs = dict(
        prompt=args.prompt,
        source_video=source_frames,
        height=h,
        width=w,
        num_frames=min(args.max_frames, len(source_frames)),
        num_inference_steps=args.num_inference_steps,
        guidance_scale=5.0,
        seed=args.seed,
        tiled=True,
    )
    if ref_image is not None:
        call_kwargs["ref_image"] = ref_image

    video = pipe(**call_kwargs)

    # --- 5. Save output ---
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    export_to_video(video, args.save_path, fps=15)
    print(f"Saved to {args.save_path}")

    # --- 6. Memory cleanup ---
    del video
    import gc
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
