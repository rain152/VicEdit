import os
import pandas as pd
import subprocess
import multiprocessing
from multiprocessing import Pool
import time

# --- Configuration ---
DATA_PATH = "/xuanyuan/private/rainyjwang/_NEW_WORKSPACE/ICL-VideoGen/Data/Bench/openve_bench.csv"
MODEL_PATH = f"models/stage1_10types"
VIDEO_ROOT = "./"
SAVE_DIR = f"./output/VicEdit-stage1/"
NUM_GPUS = 8           # Set the actual GPU count; use 1 for a conservative run.
TASKS_PER_GPU = 1        # Concurrent tasks per GPU (1 is sequential to avoid OOM).
MAX_RETRIES = 2          # Automatic retry count for OOM failures.


def run_edit_task(args):
    """Run a single video-editing task."""
    index, gpu_id, prompt, video_path = args
    full_video_path = os.path.join(VIDEO_ROOT, video_path)
    if not os.path.exists(full_video_path):
        print(f"[WARN] GPU {gpu_id} task {index}: video not found -> {full_video_path}")
        return

    save_path = os.path.join(SAVE_DIR, f"{index:04d}_{os.path.basename(video_path)}")
    if os.path.exists(save_path):
        return

    escaped_prompt = prompt.replace('"', '\\"')
    command = (
        f"HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
        f"CUDA_VISIBLE_DEVICES={gpu_id} python diffusers_demo.py "
        f"--video_path '{full_video_path}' "
        f'--prompt "{escaped_prompt}" '
        f"--save_path '{save_path}' --model_path '{MODEL_PATH}' "
        f"--max_frames 49"   # Fewer frames reduce memory usage (49 frames use roughly 60% of the original memory).
    )
    print(f"--- [GPU {gpu_id}] task {index}: {os.path.basename(video_path)} ---")

    # Retry after a delay when an OOM error occurs.
    for attempt in range(MAX_RETRIES + 1):
        try:
            result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True, timeout=600)
            print(f"--- [GPU {gpu_id}] task {index} done: {save_path} ---")
            return
        except subprocess.CalledProcessError as e:
            stderr_text = e.stderr[-2000:] if e.stderr else ""
            # Check whether the failure is an OOM error.
            if "CUDA out of memory" in stderr_text or "OutOfMemoryError" in stderr_text:
                if attempt < MAX_RETRIES:
                    wait_sec = 30 * (attempt + 1)  # 30s, 60s
                    print(f"!!! [GPU {gpu_id}] task {index} OOM (attempt {attempt+1}), retry in {wait_sec}s ...")
                    time.sleep(wait_sec)
                    continue
            print(f"!!! [GPU {gpu_id}] task {index} FAILED (exit={e.returncode}) !!!")
            print(f"  STDOUT:\n{e.stdout[-1500:]}" if e.stdout else "  STDOUT: (empty)")
            print(f"  STDERR:\n{stderr_text}" if stderr_text else "  STDERR: (empty)")
            return
        except subprocess.TimeoutExpired:
            print(f"!!! [GPU {gpu_id}] task {index} TIMEOUT (>600s) !!!")
            return


def chunked_tasks(tasks, num_gpus, per_gpu):
    """
    Group tasks into batches of at most num_gpus * per_gpu parallel tasks,
    ensuring that each GPU runs no more than per_gpu tasks concurrently.
    Return a list of task lists (outer list: batches; inner list: tasks).
    """
    batches = []
    parallel_limit = num_gpus * per_gpu
    for i in range(0, len(tasks), parallel_limit):
        batches.append(tasks[i:i + parallel_limit])
    return batches


if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    os.makedirs(SAVE_DIR, exist_ok=True)

    data = pd.read_csv(DATA_PATH)
    tasks = [
        (idx, idx % NUM_GPUS, row["prompt"], row["original_video"])
        for idx, row in data.iterrows()
    ]
    print(f"Total {len(tasks)} tasks, {NUM_GPUS} GPUs, {TASKS_PER_GPU} tasks/GPU (parallel limit: {NUM_GPUS * TASKS_PER_GPU})")

    # Run batches with at most NUM_GPUS * TASKS_PER_GPU tasks in parallel.
    batches = chunked_tasks(tasks, NUM_GPUS, TASKS_PER_GPU)
    print(f"Split into {len(batches)} batches")

    for batch_idx, batch in enumerate(batches):
        print(f"\n=== Batch {batch_idx+1}/{len(batches)} ({len(batch)} tasks) ===")
        
        with Pool(processes=len(batch)) as pool:
            pool.map(run_edit_task, batch)

        # Wait between batches so GPU memory can be fully released.
        if batch_idx < len(batches) - 1:
            print("Waiting for GPU memory release...")
            time.sleep(15)

    print("\nAll done!")
