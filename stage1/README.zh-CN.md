# VicEdit 阶段 1：本机训练

在 `/mnt/workspace/wangyuji/VicEdit` 下执行。这个阶段使用原始指令和源/目标视频对；不读取 Stage 2 的 ICL 图片、tar 或 benchmark。

```bash
bash scripts/train.sh --stage 1 --status                     # 刷新覆盖率、ready.csv 和 missing.csv
STAGE1_SCOPE=available bash scripts/train.sh --stage 1 --check-only
STAGE1_SCOPE=available bash scripts/train.sh --stage 1        # 立即使用当前完整的样本对
STAGE1_SCOPE=public bash scripts/train.sh --stage 1           # 只有公开部分的 60,000 对齐全才启动
bash scripts/train.sh --stage 1                              # 原始 10 类 70,000 对全部齐全才启动
```

每次训练开始时，会把本次使用的清单固定到新的 `ckpt/stage1_<scope>_<时间>/train.csv`。下载期间新到的数据不会改变已启动的实验。检查数据用 `--status`；训练前核验（缺数据会返回非零）用 `--check-only`，加 `--hash` 可逐字节复核权重 SHA-256。脚本默认检测可见 GPU 数，前台运行，不会自动启动正式训练；如需记录训练日志，可在调用后添加 `>train.log 2>&1`。

**数据。** 原始清单是 `VicEdit-data/metadata/train_stage1_10types.csv`，来自 [VicEdit-Data](https://huggingface.co/datasets/YujiWang132/VicEdit-Data/tree/6cc787bff711e2e69aac9f0f4224335efc824249/metadata)，SHA-256 为 `95ebad692e1240ba1bfc94aeaec80e22ac7e241b92f30b0e59698530a870ab37`。70,000 对引用 137,645 个不同的 MP4。

| CSV 路径前缀 | 目标对数 | 获取方式 |
|---|---:|---|
| `openve3m/` | 30,000 | [OpenVE-3M 六类公开分卷](https://huggingface.co/datasets/Lewandofski/OpenVE-3M/tree/d2c134f01c49d22efc2e0d9aefd798772f039a79/videos) |
| `senorita/` | 30,000 | [Señorita](https://huggingface.co/datasets/SENORITADATASET/Senorita/tree/6e2eac59caf6321353d2712e31815fda2ff573cb)，仅下载清单涉及的局部风格、inpainting、outpainting 分卷 |
| `openve3mext/creative_edit/` | 10,000 | [发布者说明](https://huggingface.co/datasets/Lewandofski/OpenVE-3M/discussions/2)：该类视频未公开。若取得原始数据，把含 `creative_edit/` 的目录软链到 `stage1/data/openve3mext` 后再次执行 `--status`。 |

公开视频来自针对整个原始数据集的压缩包，合计约 **2.61 TB 传输量**，保存在 `stage1/public_archives.json` 的固定版本清单中。获取程序并行拉取可续传的 32 MiB 分块，核验上游每个分卷的 SHA-256，仅把 CSV 引用的 MP4 发布到 `stage1/data`，再清理该组缓存；完整扫描期间需要数百 GB 至 TB 级临时空间。`transfer/extract` 是尚未通过整组校验的暂存区，不参与训练。阶段 1 原始 CSV 不会被改写；`ready.csv` 只列出两端均有非空文件的行；这项检查不等于把所有视频逐帧解码。基准视频不会用来补训练数据。

```bash
tail -f stage1/logs/data.log                       # 某组通过校验后会出现 published
bash scripts/train.sh --stage 1 --status           # 随时重新统计公开和外部挂载的视频
bash scripts/prepare_stage1_data.sh                # 原下载进程结束/中断后续传；锁防止重复写入
```

也可以令 `STAGE1_DATA_ROOT` 指向含上述三个前缀的其他目录，检查和训练须使用同一设置。

**权重。** 共约 40.43 GB（十进制）。Wan2.2-TI2V-5B 的三片 DiT 和 VAE 在 `models/Wan-AI/Wan2.2-TI2V-5B/`，Qwen2.5-VL-3B-Instruct 及其处理器在 `models/Qwen2.5-VL-3B-Instruct/`。指令编辑初始化使用 Kiwi 作者发布的[原生 720p 指令训练 checkpoint](https://huggingface.co/linyq/wan2.2_ti2v_5b_qwen25vl_3b_stage2_img_vid_720x1280_81f/tree/6c51b191134115ebd78eb65df8ee60388486f0ec)，本地为 `ckpt/kiwi_edit_instruct_720p.safetensors`，SHA-256 为 `fcaf05eaf5d469d1348cbac11e29cf5f2dbdd794c465a2e615889fa4805e0f77`。Kiwi 的 Stage 2 是 VicEdit 阶段 1 的初始化，不是 VicEdit 已训权重。它包含 DiT、MLLM LoRA、查询、连接器、源视频嵌入层，共 1,121 个初始化 tensor；当前 Stage 1 仅 DiT 子集可训练，其他参数保留并冻结。原脚本中名为 `kiwi_edit_instruct_only_merged.safetensors` 的私有文件没有随仓库提供，无法核对两者是否为同一文件。

`stage1/weights.json` 保存各文件的上游版本、大小和 SHA-256。需要重新获取时：`stage1/venv/bin/python scripts/prepare_stage1_weights.py`。训练直接读取本机文件，不会隐式在线拉模型。

**环境和启动参数。** 项目虚拟环境在 `stage1/venv`，使用此集群镜像已有的 PyTorch 2.11.0+cu128、Accelerate 1.11.0、DeepSpeed 0.18.4，另固定 Transformers 4.57.1。新建同类节点环境可运行 `bash scripts/setup_stage1_env.sh`。默认按论文附录 D.1 只更新 DiT，冻结 MLLM 和源视频嵌入层。运行参数：最多 81 帧、360,000 像素、BF16、ZeRO-3、优化器卸载到 CPU、梯度累积 2、保留初始化 Kiwi LoRA rank 64 但不更新、学习率 1e-5、2 轮。默认输出目录各次运行独立；可通过 `OUTPUT_PATH` 自定义。多机设置相同的 `STAGE1_RUN_ID`、`NUM_MACHINES`、`MASTER_ADDR`、`MASTER_PORT` 和每机相应的 `MACHINE_RANK`、`NPROC_PER_NODE`；各机需要共享相同路径。

`bash scripts/train.sh --stage 1 --smoke` 会用一对已验证的视频跑一次小尺寸（128×160、5 帧）前向、反向、优化器更新和 checkpoint 回读。测试 checkpoint 保留供检查，不应作为正式训练初始化。`--dry-run` 只显示命令，不检查完整性、不创建训练目录。

历史上已在单张 H20D 上验证旧配方的一步训练（loss 0.3021、1,121 个可训练 tensor）；参见 [旧短步日志](logs/smoke.log) 和 [旧参数核对](logs/weight_shapes.log)。这些日志不代表本次 DiT-only 配方已完成 GPU 验证。本次 CPU 回归已验证包括初始化 LoRA 在内的全部 MLLM 参数被冻结；完整训练与默认分辨率显存峰值尚未验证。

Stage 1 新 checkpoint 只保存 DiT 参数。进入 Stage 2/3 或推理时，需先加载 Kiwi 初始化，再叠加 Stage 1 checkpoint；参见 [论文对齐与权重覆盖链](../PAPER_ALIGNMENT.zh-CN.md#权重兼容与推理)。
