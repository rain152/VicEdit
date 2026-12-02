import os
import pandas as pd
import subprocess
import multiprocessing
from multiprocessing import Pool
import time

# --- 配置 ---
DATA_PATH = "/xuanyuan/private/rainyjwang/_NEW_WORKSPACE/ICL-VideoGen/Data/Bench/openve_bench.csv"
MODEL_PATH = f"models/stage1_10types"
VIDEO_ROOT = "./"
SAVE_DIR = f"./output/VicEdit-stage1/"
NUM_GPUS = 8           # ← 改为实际 GPU 数量！默认保守设为1
TASKS_PER_GPU = 1        # ← 每张卡同时跑几个任务（1=串行，避免OOM）
MAX_RETRIES = 2          # ← OOM自动重试次数


def run_edit_task(args):
    """执行单个视频编辑任务"""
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
        f"--max_frames 49"   # 减少帧数降低显存 (49帧 ≈ 原来的60%显存)
    )
    print(f"--- [GPU {gpu_id}] task {index}: {os.path.basename(video_path)} ---")

    # 重试机制：遇到OOM时等待后重试
    for attempt in range(MAX_RETRIES + 1):
        try:
            result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True, timeout=600)
            print(f"--- [GPU {gpu_id}] task {index} done: {save_path} ---")
            return
        except subprocess.CalledProcessError as e:
            stderr_text = e.stderr[-2000:] if e.stderr else ""
            # 判断是否为OOM错误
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
    将任务分组，每组最多 num_gpus * per_gpu 个任务并行，
    保证每张卡同时只有 per_gpu 个任务。
    返回任务列表的列表（外层=批次，内层=该批次的任务）。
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

    # 分批执行：每批最多 NUM_GPUS * TASKS_PER_GPU 个任务并行
    batches = chunked_tasks(tasks, NUM_GPUS, TASKS_PER_GPU)
    print(f"Split into {len(batches)} batches")

    for batch_idx, batch in enumerate(batches):
        print(f"\n=== Batch {batch_idx+1}/{len(batches)} ({len(batch)} tasks) ===")
        
        with Pool(processes=len(batch)) as pool:
            pool.map(run_edit_task, batch)

        # 批次间等待，确保GPU显存完全释放
        if batch_idx < len(batches) - 1:
            print("Waiting for GPU memory release...")
            time.sleep(15)

    print("\nAll done!")
