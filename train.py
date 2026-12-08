"""The single VicEdit training entry point for paper Stages 1, 2 and 3.

Use scripts/train.sh for offline preflight and distributed launch.
"""

import json
import os
from pathlib import Path
import random

import torch
from PIL import Image
from diffsynth.pipelines.wan_video_icl import WanVideoPipeline, DEBUG
from diffsynth.trainers.utils import DiffusionTrainingModule, ModelLogger, launch_mix_training_task, wan_parser
from diffsynth.trainers.unified_dataset import UnifiedDataset
os.environ["TOKENIZERS_PARALLELISM"] = "false"

ROOT = Path(__file__).resolve().parent
CONTEXT_MODULES = ",".join((
    "mllm.icl_queries", "mllm.icl_modality_embeddings",
    "mllm.icl_instruction_queries", "mllm.icl_connector",
    "mllm.icl_query_modulator", "mllm.connetor",
))
ICL_TASK_TYPES = ("icl_single", "icl_pairs", "openve_icl")


# =============================================================================
# ICL dataset — published SI/IP/VP training manifest
# =============================================================================

class ICLDataset(torch.utils.data.Dataset):
    """
    Dataset for ICL video editing tasks.
    Handles icl_single, icl_pairs, and openve_icl tasks from the merged JSON.

    Each item returns a dict with:
      - src_video: list of PIL Images (source video frames)
      - tgt_video: list of PIL Images (target video frames)
      - icl_src: None (SI), PIL Image (IP), or list of PIL Images (VP)
      - icl_tgt: PIL Image OR list of PIL Images (ICL example — image or video frames)
      - prompt: str (edit prompt, encoded by the DCI instruction branch)
      - task_type: str ("icl_single" | "icl_pairs" | "openve_icl")

    For openve_icl, icl_src/icl_tgt are video frame lists (not single images),
    allowing the MLLM to extract semantic tokens from full video examples.
    """

    def __init__(
        self,
        metadata_path,
        task_type="icl_pairs",  # icl_single, icl_pairs, or openve_icl
        video_base_path="",     # base path for relative video paths
        num_frames=81,
        max_pixels=360000,
        height=None,
        width=None,
        height_division_factor=32,
        width_division_factor=32,
        time_division_factor=4,
        time_division_remainder=1,
        repeat=1,
    ):
        self.task_type = task_type
        self.video_base_path = video_base_path
        self.num_frames = num_frames
        self.max_pixels = max_pixels
        self.height = height
        self.width = width
        self.height_division_factor = height_division_factor
        self.width_division_factor = width_division_factor
        self.time_division_factor = time_division_factor
        self.time_division_remainder = time_division_remainder
        self.repeat = repeat

        with open(metadata_path, "r") as f:
            all_data = json.load(f)

        if task_type not in ICL_TASK_TYPES:
            raise ValueError(f"Unknown ICL task type: {task_type}")
        self.data = all_data[task_type]
        if not self.data:
            raise ValueError(f"Empty ICL dataset: {task_type}")
        print(f"ICLDataset ({task_type}): {len(self.data)} samples loaded, video_base_path={video_base_path}")

    def _resolve_path(self, path):
        """If path is relative, prepend video_base_path."""
        if os.path.isabs(path):
            return path
        return os.path.join(self.video_base_path, path)

    def crop_and_resize(self, image, target_height, target_width):
        import torchvision
        width, height = image.size
        scale = max(target_width / width, target_height / height)
        image = torchvision.transforms.functional.resize(
            image,
            (round(height * scale), round(width * scale)),
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR,
        )
        image = torchvision.transforms.functional.center_crop(image, (target_height, target_width))
        return image

    def get_height_width(self, image):
        if self.height is not None and self.width is not None:
            return self.height, self.width
        width, height = image.size
        if width * height > self.max_pixels:
            scale = (width * height / self.max_pixels) ** 0.5
            height, width = int(height / scale), int(width / scale)
        height = height // self.height_division_factor * self.height_division_factor
        width = width // self.width_division_factor * self.width_division_factor
        return height, width

    def load_image(self, path):
        image = Image.open(self._resolve_path(path)).convert("RGB")
        h, w = self.get_height_width(image)
        return self.crop_and_resize(image, h, w)

    def load_video(self, path):
        import imageio
        reader = imageio.get_reader(self._resolve_path(path))
        total_frames = int(reader.count_frames())
        num_frames = min(self.num_frames, total_frames)
        while num_frames > 1 and num_frames % self.time_division_factor != self.time_division_remainder:
            num_frames -= 1
        frames = []
        for frame_id in range(num_frames):
            frame = reader.get_data(frame_id)
            frame = Image.fromarray(frame)
            h, w = self.get_height_width(frame)
            frame = self.crop_and_resize(frame, h, w)
            frames.append(frame)
        reader.close()
        return frames

    def __getitem__(self, data_id):
        max_retry = 30
        retry_count = 0
        while retry_count < max_retry:
            try:
                item = self.data[data_id % len(self.data)]

                if self.task_type == "icl_single":
                    return self._process_icl_single(item)
                elif self.task_type == "openve_icl":
                    return self._process_openve_icl(item)
                else:  # "icl_pairs"
                    return self._process_icl_pairs(item)
            except Exception as e:
                print(f"Error {retry_count}/{max_retry} loading data {data_id}: {e}")
                retry_count += 1
                data_id = random.randint(0, len(self.data) - 1)
                continue
        raise ValueError(f"Failed to load data {data_id} after {max_retry} retries.")

    def _process_icl_single(self, item):
        """SI guidance contains only the reference image, never a fabricated before."""
        src_video = self.load_video(item["src_video"])
        tgt_video = self.load_video(item["tgt_video"])
        err = self._check_paired_size(src_video, tgt_video)
        if err:
            raise ValueError(err)
        return {
            "src_video": src_video,
            "tgt_video": tgt_video,
            "icl_src": None,
            "icl_tgt": self.load_image(item["icl_image_path"]),
            "prompt": item.get("edit_prompt", ""),
            "task_type": "icl_single",
            "icl_modality": "si",
        }

    def _process_icl_pairs(self, item):
        """
        icl_pairs task:
          - original_video / video: source/target video paths
          - icl_src_image_path / icl_tgt_image_path: ICL before/after image pair
          - video_prompt / edit_instruction: text descriptions
        """
        src_video = self.load_video(item["original_video"])
        tgt_video = self.load_video(item["video"])

        # Check paired size
        err = self._check_paired_size(src_video, tgt_video)
        if err:
            raise ValueError(err)

        # ICL example: before/after image pair
        icl_src = self.load_image(item["icl_src_image_path"])
        icl_tgt = self.load_image(item["icl_tgt_image_path"])

        return {
            "src_video": src_video,
            "tgt_video": tgt_video,
            "icl_src": icl_src,
            "icl_tgt": icl_tgt,
            "prompt": item.get("edit_instruction", item.get("video_prompt", "")),
            "task_type": "icl_pairs",
        }

    def _process_openve_icl(self, item):
        """
        openve_icl uses video references, not images, to extract semantic tokens.

        Record structure (produced by merge_icl_tasks.py):
          - src_video / tgt_video: training source/target videos (example_2)
          - icl_src_video_path / icl_tgt_video_path: ICL reference videos (example_1)
          - prompt: editing instruction

        Reference types:
          - icl_single/icl_pairs: PIL images (icl_src is None for single images)
          - openve_icl: lists of PIL images representing video frame sequences
            The MLLM uses actual video inputs and Q_base + E_vp for semantic tokens.
        """
        # Training source/target videos (example_2).
        src_video = self.load_video(item["src_video"])
        tgt_video = self.load_video(item["tgt_video"])

        # Check paired size
        err = self._check_paired_size(src_video, tgt_video)
        if err:
            raise ValueError(err)

        # ICL reference videos (example_1).
        # Unlike icl_pairs, load video frame sequences rather than single images.
        icl_src_video = self.load_video(item["icl_src_video_path"])
        icl_tgt_video = self.load_video(item["icl_tgt_video_path"])

        return {
            "src_video": src_video,
            "tgt_video": tgt_video,
            "icl_src": icl_src_video,   # List of PIL images (video frames).
            "icl_tgt": icl_tgt_video,   # List of PIL images (video frames).
            "prompt": item.get("prompt", ""),
            "task_type": "openve_icl",
        }

    def _check_paired_size(self, data1, data2):
        err_message = ""
        if data1[0].size[0] != data2[0].size[0]:
            err_message += f'mismatch width size {data1[0].size[0]} {data2[0].size[0]}'
        if data1[0].size[1] != data2[0].size[1]:
            err_message += f'mismatch height size {data1[0].size[1]} {data2[0].size[1]}'
        if len(data1) != len(data2):
            err_message += f'mismatch frame length {len(data1)} {len(data2)}'
        return err_message

    def __len__(self):
        return len(self.data) * self.repeat


# =============================================================================
# ICL Training Module
# =============================================================================

class VicEditTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None, audio_processor_config=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="q_proj,k_proj,v_proj,o_proj", lora_rank=32, lora_checkpoint=None,
        dit_lora_base_model=None, dit_lora_target_modules="q,k,v,o,ffn.0,ffn.2", dit_lora_rank=32,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        checkpoint=None,
        base_checkpoint=None,
        freeze_mllm=False,
        num_image_queries=256,
        num_video_queries=512,
        num_icl_queries=512,
        max_object_token=768,
        mllm_model='Qwen/Qwen2.5-VL-3B-Instruct',
        mllm_max_frame=16,
        mllm_max_pixels_per_frame=512*512,
        mllm_gradient_checkpointing=False,
    ):
        super().__init__()
        # Load models
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, enable_fp8_training=False)
        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device="cpu",
            model_configs=model_configs,
            audio_processor_config=audio_processor_config,
            num_image_queries=num_image_queries,
            num_video_queries=num_video_queries,
            num_icl_queries=num_icl_queries,
            max_object_token=max_object_token,
            mllm_model=mllm_model,
            mllm_max_frame=mllm_max_frame,
            mllm_max_pixels_per_frame=mllm_max_pixels_per_frame,
            mllm_gradient_checkpointing=mllm_gradient_checkpointing,
        )
        # The selected stage controls the trainable groups and LoRA adapters.
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint=lora_checkpoint,
            dit_lora_base_model=dit_lora_base_model, dit_lora_target_modules=dit_lora_target_modules, dit_lora_rank=dit_lora_rank,
            enable_fp8_training=False, checkpoint=checkpoint,
            base_checkpoint=base_checkpoint, freeze_mllm=freeze_mllm,
        )

        # Missing query banks are initialized by the encoder checkpoint loader.
        # Never overwrite learned ICL queries after loading a resume checkpoint.

        # Store other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary

    def forward_preprocess(self, data, vae=None):
        # Stage 1 uses source + instruction; Stages 2/3 also supply an ICL reference.
        prompt = data.get("prompt", "")
        inputs_posi = {"prompt": prompt}
        inputs_nega = {}

        # Shared inputs
        inputs_shared = {
            "prompt": prompt,
            "input_video": data["tgt_video"],
            "src_video": data["src_video"],
            "height": data["tgt_video"][0].size[1],
            "width": data["tgt_video"][0].size[0],
            "num_frames": len(data["tgt_video"]),
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
            "vae": vae,
        }

        # Preserve the three reference structures and pass an explicit modality.
        if "icl_src" in data and "icl_tgt" in data:
            task_type = data.get("task_type", "icl_pairs")
            modality = data.get("icl_modality", {
                "icl_single": "si", "icl_pairs": "ip", "openve_icl": "vp",
            }.get(task_type))
            if modality is None:
                raise ValueError(f"Unknown ICL task type: {task_type}")
            inputs_shared["icl_example"] = (
                data["icl_tgt"] if modality == "si" else (data["icl_src"], data["icl_tgt"])
            )
            inputs_shared["icl_modality"] = modality
            inputs_shared["is_video_icl"] = modality == "vp"
        else:
            inputs_shared["icl_example"] = None
            inputs_shared["icl_modality"] = None
            inputs_shared["is_video_icl"] = False

        # Extra inputs (source_input for VAE conditioning, etc.)
        for extra_input in self.extra_inputs:
            if extra_input == "source_input":
                inputs_shared["source_input"] = data["src_video"]
            elif extra_input == "ref_image":
                inputs_shared["ref_image"] = None

        # Run pipeline units
        for unit in self.pipe.units:
            inputs_shared, inputs_posi, inputs_nega = self.pipe.unit_runner(
                unit, self.pipe, inputs_shared, inputs_posi, inputs_nega
            )
        return {**inputs_shared, **inputs_posi}

    def forward(self, data, inputs=None, vae=None):
        if DEBUG: print("VicEditTrainingModule Raw Input", data.keys())
        if inputs is None:
            inputs = self.forward_preprocess(data, vae)
        models = {name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models}
        loss = self.pipe.training_loss(**models, **inputs)
        return loss


# =============================================================================
# Main — argument parsing and training launch
# =============================================================================

def training_parser():
    parser = wan_parser()
    parser.description = "VicEdit training: Stage 1 (DiT), 2 (context), 3 (joint LoRA)."
    parser.add_argument("--stage", type=int, choices=(1, 2, 3), required=True,
                        help="Paper training stage; all stages use this entry point.")
    parser.add_argument("--icl_metadata_path", type=str,
                        default=str(ROOT / "VicEdit-data/metadata/icl_train_stage2.json"),
                        help="Path to the ICL tasks merged JSON file.")
    parser.add_argument("--icl_task_types", type=str, default="icl_single,icl_pairs,openve_icl",
                        help="Comma-separated ICL task types (icl_pairs, icl_single, openve_icl).")
    parser.add_argument("--icl_video_base_path", type=str, default=str(ROOT / "stage1/data"),
                        help="Base path for all relative ICL media paths.")
    parser.set_defaults(
        learning_rate=1e-5, num_epochs=None, max_pixels=360000,
        lora_base_model="mllm.model.model.language_model",
        lora_target_modules="q_proj,k_proj,v_proj,o_proj", lora_rank=64,
        extra_inputs="source_input", remove_prefix_in_ckpt="pipe.",
        output_path=str(ROOT / "ckpt/vicedit"),
        project_name="vicedit", mllm_model=str(ROOT / "models/Qwen2.5-VL-3B-Instruct"),
    )
    return parser


def configure_stage(args):
    """Apply the paper recipe before constructing datasets or loading weights."""
    if args.num_epochs is None:
        args.num_epochs = 2 if args.stage == 1 else 4
    if args.trainable_models is None:
        args.trainable_models = "dit" if args.stage == 1 else CONTEXT_MODULES
    if args.stage == 1:
        args.freeze_mllm = True
    elif args.freeze_mllm:
        raise ValueError("Stages 2/3 must train the context modules; --freeze_mllm is Stage 1 only.")
    if args.stage == 3 and args.dit_lora_base_model is None:
        args.dit_lora_base_model = "dit"
    if args.stage != 3 and args.dit_lora_base_model is not None:
        raise ValueError("DiT LoRA is only enabled in Stage 3.")
    if args.stage != 1:
        args.mllm_gradient_checkpointing = True
        args.find_unused_parameters = True
    return args


def build_datasets(args):
    common = dict(
        num_frames=args.num_frames,
        max_pixels=args.max_pixels, height=args.height, width=args.width,
        height_division_factor=32, width_division_factor=32,
    )
    if args.stage == 1:
        datasets = []
        for metadata, frames in (
            (args.img_dataset_metadata_path, 1),
            (args.vid_dataset_metadata_path, args.num_frames),
            (args.vid_ref_dataset_metadata_path, args.num_frames),
        ):
            datasets.append(UnifiedDataset(
                base_path=args.dataset_base_path, metadata_path=metadata,
                repeat=args.dataset_repeat, data_file_keys=args.data_file_keys.split(","),
                main_data_operator=UnifiedDataset.default_video_operator(
                    base_path=args.dataset_base_path, **{**common, "num_frames": frames},
                    time_division_factor=4, time_division_remainder=1,
                ),
            ) if metadata else None)
        if not any(dataset is not None and len(dataset) for dataset in datasets):
            raise ValueError("Stage 1 requires a non-empty instruction dataset manifest.")
        return tuple(datasets)

    task_types = [task.strip() for task in args.icl_task_types.split(",")]
    if not task_types or any(task not in ICL_TASK_TYPES for task in task_types):
        raise ValueError(f"Choose ICL task types from {', '.join(ICL_TASK_TYPES)}.")
    if len(task_types) != len(set(task_types)):
        raise ValueError("Duplicate ICL task types are not allowed.")
    datasets = {
        task: ICLDataset(
            metadata_path=args.icl_metadata_path, task_type=task,
            video_base_path=args.icl_video_base_path, repeat=args.dataset_repeat, **common,
        ) for task in task_types
    }
    video_datasets = [datasets[task] for task in ("icl_pairs", "openve_icl") if task in datasets]
    video_dataset = None
    if video_datasets:
        video_dataset = (torch.utils.data.ConcatDataset(video_datasets)
                         if len(video_datasets) > 1 else video_datasets[0])
    return None, video_dataset, datasets.get("icl_single")


def main(argv=None):
    parser = training_parser()
    args = parser.parse_args(argv)
    try:
        configure_stage(args)
        dataset, vid_dataset, vid_ref_dataset = build_datasets(args)
    except ValueError as error:
        parser.error(str(error))
    model = VicEditTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        audio_processor_config=args.audio_processor_config,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        dit_lora_base_model=args.dit_lora_base_model,
        dit_lora_target_modules=args.dit_lora_target_modules,
        dit_lora_rank=args.dit_lora_rank,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        checkpoint=args.checkpoint,
        base_checkpoint=args.base_checkpoint,
        freeze_mllm=args.freeze_mllm,
        mllm_model=args.mllm_model,
        num_image_queries=args.num_image_queries,
        num_video_queries=args.num_video_queries,
        num_icl_queries=args.num_icl_queries,
        max_object_token=args.max_object_token,
        mllm_max_frame=args.mllm_max_frame,
        mllm_max_pixels_per_frame=args.mllm_max_pixels_per_frame,
        mllm_gradient_checkpointing=args.mllm_gradient_checkpointing,
    )
    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
    )

    launch_mix_training_task(
        dataset=dataset,
        vid_dataset=vid_dataset,
        vid_ref_dataset=vid_ref_dataset,
        model=model,
        model_logger=model_logger,
        args=args,
    )


if __name__ == "__main__":
    main()
