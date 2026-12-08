# Vic branch 与论文对齐

依据本地 `VicEdit.pdf` 第 5–6 页 §3.3 和第 20 页附录 D.1。本次对齐的是原生 `diffsynth` 模型路径，不是已训练权重或完整复现结果。

## 输入与 query

| 模态 | `icl_example` | `icl_modality` | Vic 分支输入 |
|---|---|---|---|
| 单图 SI | `PIL.Image` 或图片路径 | `si` | 仅参考图，不拼入源视频首帧 |
| 图片对 IP | `(before_image, after_image)` | `ip` | 两张图片 |
| 视频对 VP | `(before_frames, after_frames)` 或两个视频路径 | `vp` | 两个真正的 video 输入，均匀采样到 `mllm_max_frame` 上限 |

省略模态时按参考结构推断。显式模态与数据冲突时抛错，不静默降级。兼容旧 `(None, image)`、`(image, None)` 单图表示；不接受不完整的视频对。

```python
pipe(prompt=prompt, src_video=source_frames, source_input=source_frames,
     icl_example=reference_image, icl_modality="si")
pipe(prompt=prompt, src_video=source_frames, source_input=source_frames,
     icl_example=(before, after), icl_modality="ip")  # 视频对用 "vp"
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

默认每组 512 个 query，Qwen2.5-VL-3B 的维度为 2048。三种模态不是各一个 token，也不是完全不共享的 query。ICL 指令分支输入文本和调制后的 query；源视频另经 VAE/source embedder 输入 DiT。无 ICL 时保留 Kiwi 的源图/视频 + 指令路径。

query 特征按 `<|object_ref_start|>` 实际位置提取，不混入聊天结束符。MLP_shift 仅末层零初始化，避免隐藏层无法学习。训练与推理只使用 `wan_video_icl.py` 和 `VicEditMLLMEmbedder`，旧版本管线已移除；不再分别使用 gate、内容均值调制或长度不等时丢弃参考 token 的旧逻辑。

## 训练入口与冻结策略

| 阶段 | 更新 | 冻结 |
|---|---|---|
| 1 | 完整 DiT | MLLM、queries、connectors、已有 Kiwi MLLM LoRA、VAE/source embedder |
| 2 | MASD/DCI、ICL 指令 query、两个 connector、MLLM 语言 LoRA64 | DiT、MLLM 预训练语言/视觉权重、VAE/source embedder |
| 3 | context 模块、MLLM 语言 LoRA64、DiT LoRA32 | 两个 backbone、视觉编码器、VAE/source embedder |

训练只有一个 Python 入口 `train.py` 和一个启动脚本 `scripts/train.sh`，通过 `--stage 1/2/3` 选择阶段。旧训练文件和兼容启动封装已删除，仍可从 Git 恢复；阶段不是代码版本。Stage 1 为 2 轮，Stage 2/3 为 4 轮，默认学习率均为 `1e-5`。Stage 3 采用附录 D.1 的 LoRA 配方。正式多卡规模和显存峰值未实测。

```bash
# 只显示命令，不启动训练，也不验证数据/权重完整性
bash scripts/train.sh --stage 2 --dry-run
bash scripts/train.sh --stage 3 --dry-run

# 正式训练前只检查 checkpoint 和全部参考媒体；不下载、不训练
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

多机用 `NUM_MACHINES`、`MACHINE_RANK`、`MASTER_ADDR`、`MASTER_PORT`，所有节点须设置同一个 `OUTPUT_PATH`（Stage 1 也可使用共同的 `STAGE1_RUN_ID`）。可通过 `ICL_METADATA`、`KIWI_CHECKPOINT`、`OUTPUT_PATH`、`RESUME_CHECKPOINT` 覆盖路径。启动脚本默认前台运行，不自动后台启动，也不再允许通过 `ICL_ENTRYPOINT` 切换旧版本。额外训练参数直接传给 `train.py`，例如 `bash scripts/train.sh --stage 3 --num_epochs 1`。

数据根目录需同时包含清单引用的视频和 `icl_examples/ICL_single_image`、`icl_examples/ICL_pairs` 图片。预检只检查文件存在且非空，不逐帧解码，不补数据。

**尚未对齐的训练边界：** 当前保留原 `MixDataloader` 的单样本混合采样与梯度累计，不保证每个单卡 microbatch 同时包含 SI/IP/VP；论文的严格批内混合及 16 卡 ZeRO-3 训练仍需另行验证。当前发布清单实际为 59,999 SI + 99,907 IP + 40,070 VP = 199,976 条，与附录所述 200,070 条不同；没有人为补造缺少的 94 条。

## 权重兼容与推理

Kiwi 仍作为初始化；不会生成或伪称训练好的 Vic 权重。缺少新 query bank 时从 Kiwi video queries 初始化；旧 ICL checkpoint 缺少模态偏移时告警并以零偏移兼容。恢复新 Vic checkpoint 时不再覆盖已有 ICL query。

checkpoint 只保存可训练参数，底层 DiT/source embedder 需要初始化链：Kiwi → Stage 1 → Stage 2 → Stage 3（如有）。训练用可重复的 `--base_checkpoint` 后接 `--checkpoint`；推理用可重复的 `--base_ckpt` 后接 `--ckpt`。MLLM/DiT LoRA 在完整覆盖链合并后仅合入一次。插入 LoRA 后，完整 DiT 参数也会映射到正确的 `base_layer`。

```bash
source scripts/stage1_env.sh
"$VICEDIT_PYTHON" infer_icl_v2.py \
  --base_ckpt ckpt/kiwi_edit_instruct_720p.safetensors \
  --base_ckpt /path/to/stage1.safetensors \
  --ckpt /path/to/stage2.safetensors \
  --src_video /path/to/source.mp4 --prompt "Apply this appearance" \
  --icl_src /path/to/reference.webp --icl_modality si --output /path/to/output.mp4
```

IP 用 `--icl_src before.webp --icl_tgt after.webp --icl_modality ip`；VP 用两个视频路径和 `--icl_modality vp`。推理程序同时传入源视频的 DiT conditioning。

`utils/convert_diffusers` 仍是旧转换路径，未迁移新增 MASD/DCI 参数；不要用它导出并声称保留本次三模态能力。

## 验证

```bash
source scripts/stage1_env.sh
"$VICEDIT_PYTHON" -m unittest discover -s tests -p 'test_vicedit*.py' -v
```

包含真实视觉预处理、路由、模态偏移、query 位置、DCI、融合、梯度、checkpoint 恢复、Stage 1 冻结及两种 LoRA 加载测试；另有随机初始化的缩小版真实 Qwen2.5-VL 三模态前向/反向测试。统一训练入口还验证三个阶段的默认参数、数据集分流、四层权重覆盖链和不依赖模型文件的 dry-run。测试中的 4 query、8/32 维不是正式配置。没有运行完整 Wan 视频生成、正式训练或多卡 ZeRO-3。
