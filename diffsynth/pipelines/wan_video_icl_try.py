import torch, warnings, glob, os, types
import numpy as np
from PIL import Image, ImageOps
from einops import repeat, rearrange
from typing import Optional, Union
import numpy as np
from PIL import Image
from tqdm import tqdm
from typing import Optional
from typing_extensions import Literal
import random
from ..utils import BasePipeline, ModelConfig, PipelineUnit, PipelineUnitRunner
from ..models import ModelManager, load_state_dict
from ..models.wan_video_dit import WanModel, RMSNorm, sinusoidal_embedding_1d, ConditionalEmbedder
from ..models.wan_video_vae import WanVideoVAE, RMS_norm, CausalConv3d, Upsample
from ..models.mllm_encoder import QwenVLMLLMEncoder
from .vicedit_units import VicEditMLLMEmbedder
from ..schedulers.flow_match import FlowMatchScheduler
from ..vram_management import enable_vram_management, AutoWrappedModule, AutoWrappedLinear, WanAutoCastLayerNorm
from ..lora import GeneralLoRALoader
import deepspeed

DEBUG = False
# DEBUG = True


class WanVideoPipeline(BasePipeline):
    def __init__(self, device="cuda", torch_dtype=torch.bfloat16):
        super().__init__(
            device=device, torch_dtype=torch_dtype,
            height_division_factor=16, width_division_factor=16,
            time_division_factor=4, time_division_remainder=1,
        )
        self.scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
        self.dit: WanModel = None
        self.vae: WanVideoVAE = None
        # ------ mllm encoder -----------
        self.mllm: QwenVLMLLMEncoder = None
        self.vae_condition: ConditionalEmbedder = None
        # ------ mllm encoder -----------
        self.in_iteration_models = ("dit", "vae_condition")
        self.unit_runner = PipelineUnitRunner()
        self.units = [
            WanVideoUnit_ShapeChecker(),
            WanVideoUnit_NoiseInitializer(),
            WanVideoUnit_MLLMEmbedder(),
            WanVideoUnit_InputVideoEmbedder(),
            WanVideoUnit_CfgMerger(),
        ]
        self.post_units = []
        self.model_fn = model_fn_wan_video

    def load_lora(
        self,
        module: torch.nn.Module,
        lora_config: Union[ModelConfig, str] = None,
        alpha=1,
        hotload=False,
        state_dict=None,
    ):
        if state_dict is None:
            if isinstance(lora_config, str):
                lora = load_state_dict(lora_config, torch_dtype=self.torch_dtype, device=self.device)
            else:
                lora_config.download_if_necessary()
                lora = load_state_dict(lora_config.path, torch_dtype=self.torch_dtype, device=self.device)
        else:
            lora = state_dict
        print(lora.keys())
        if hotload:
            for name, module in module.named_modules():
                if isinstance(module, AutoWrappedLinear):
                    lora_a_name = f'{name}.lora_A.default.weight'
                    lora_b_name = f'{name}.lora_B.default.weight'
                    if lora_a_name in lora and lora_b_name in lora:
                        module.lora_A_weights.append(lora[lora_a_name] * alpha)
                        module.lora_B_weights.append(lora[lora_b_name])
        else:
            loader = GeneralLoRALoader(torch_dtype=self.torch_dtype, device=self.device)
            loader.load(module, lora, alpha=alpha)

    def training_loss(self, **inputs):
        max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * self.scheduler.num_train_timesteps)
        min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * self.scheduler.num_train_timesteps)
        timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
        timestep = self.scheduler.timesteps[timestep_id].to(dtype=self.torch_dtype, device=self.device)
        inputs["latents"] = self.scheduler.add_noise(inputs["input_latents"], inputs["noise"], timestep)
        training_target = self.scheduler.training_target(inputs["input_latents"], inputs["noise"], timestep)

        noise_pred = self.model_fn(**inputs, timestep=timestep, scheduler=self.scheduler)

        loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
        loss = loss * self.scheduler.training_weight(timestep)
        return loss

    @staticmethod
    def from_pretrained(
        torch_dtype: torch.dtype = torch.bfloat16,
        device: Union[str, torch.device] = "cuda",
        model_configs: list[ModelConfig] = [],
        tokenizer_config: ModelConfig = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/*"),
        audio_processor_config: ModelConfig = None,
        redirect_common_files: bool = False,
        use_usp=False,
        checkpoint: str = None,
        # Kiwi-Edit 原版 query 参数
        num_image_queries=256,
        num_video_queries=512,
        # MASD base queries; SI/IP/VP each add a learned modality offset.
        num_icl_queries=512,
        # 其他
        max_object_token=768,
        mllm_model: str='Qwen/Qwen2.5-VL-3B-Instruct',
        mllm_max_frame: int=16,
        mllm_max_pixels_per_frame: int=512*512,
        mllm_gradient_checkpointing: bool=False,
    ):
        if redirect_common_files:
            redirect_dict = {
                "models_t5_umt5-xxl-enc-bf16.pth": "Wan-AI/Wan2.1-T2V-1.3B",
                "Wan2.1_VAE.pth": "Wan-AI/Wan2.1-T2V-1.3B",
                "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth": "Wan-AI/Wan2.1-I2V-14B-480P",
            }
            for model_config in model_configs:
                if model_config.origin_file_pattern is None or model_config.model_id is None:
                    continue
                if model_config.origin_file_pattern in redirect_dict and model_config.model_id != redirect_dict[model_config.origin_file_pattern]:
                    print(f"Redirected: {model_config.model_id} -> {redirect_dict[model_config.origin_file_pattern]}")
                    model_config.model_id = redirect_dict[model_config.origin_file_pattern]

        pipe = WanVideoPipeline(device=device, torch_dtype=torch_dtype)
        model_manager = ModelManager()
        for model_config in model_configs:
            model_config.skip_download = True
            model_config.download_if_necessary(use_usp=use_usp)
            model_manager.load_model(
                model_config.path,
                device=model_config.offload_device or device,
                torch_dtype=model_config.offload_dtype or torch_dtype
            )

        dit = model_manager.fetch_model("wan_video_dit", index=2)
        pipe.dit = dit
        pipe.mllm = QwenVLMLLMEncoder(
            model_path=mllm_model,
            device=device,
            dit_dim=dit.dim,
            # Kiwi-Edit 原版 queries（Path A 用）
            num_image_queries=num_image_queries,
            num_video_queries=num_video_queries,
            # ICL queries（Path B 用）
            num_icl_queries=num_icl_queries,
            max_object_token=max_object_token,
            max_frames=mllm_max_frame,
            max_pixels_per_frame=mllm_max_pixels_per_frame,
            gradient_checkpointing=mllm_gradient_checkpointing,
        )

        pipe.vae_condition = ConditionalEmbedder(in_dim=dit.in_dim, dim=dit.dim, patch_size=dit.patch_size, zero_init=True)
        pipe.vae = model_manager.fetch_model("wan_video_vae")
        if pipe.vae is not None:
            pipe.height_division_factor = pipe.vae.upsampling_factor * 2
            pipe.width_division_factor = pipe.vae.upsampling_factor * 2

        return pipe

    @torch.no_grad()
    def __call__(
        self,
        # Prompt
        prompt: str,
        negative_prompt: Optional[str] = "",
        input_video: Optional[list[Image.Image]] = None,
        src_video: Optional[list[Image.Image]] = None,
        source_input: Optional[list[Image.Image]] = None,
        # SI: a single image; IP/VP: a before/after image or video pair.
        icl_example: Optional[Union[Image.Image, tuple]] = None,
        icl_modality: Optional[str] = None,
        is_video_icl: bool = False,
        denoising_strength: Optional[float] = 1.0,
        seed: Optional[int] = None,
        rand_device: Optional[str] = "cpu",
        height: Optional[int] = 480,
        width: Optional[int] = 832,
        num_frames=81,
        cfg_scale: Optional[float] = 5.0,
        cfg_merge: Optional[bool] = False,
        switch_DiT_boundary: Optional[float] = 0.875,
        num_inference_steps: Optional[int] = 50,
        sigma_shift: Optional[float] = 5.0,
        tiled: Optional[bool] = True,
        tile_size: Optional[tuple[int, int]] = (30, 52),
        tile_stride: Optional[tuple[int, int]] = (15, 26),
        sliding_window_size: Optional[int] = None,
        sliding_window_stride: Optional[int] = None,
        tea_cache_l1_thresh: Optional[float] = None,
        tea_cache_model_id: Optional[str] = "",
        progress_bar_cmd=tqdm,
    ):
        self.scheduler.set_timesteps(num_inference_steps, denoising_strength=denoising_strength, shift=sigma_shift)

        inputs_posi = {"prompt": prompt}
        inputs_nega = {"negative_prompt": negative_prompt}
        inputs_shared = {
            "prompt": prompt,
            "input_video": input_video, "denoising_strength": denoising_strength,
            "src_video": src_video, "source_input": source_input,
            "icl_example": icl_example,
            "icl_modality": icl_modality, "is_video_icl": is_video_icl,
            "seed": seed, "rand_device": rand_device,
            "height": height, "width": width, "num_frames": num_frames,
            "cfg_scale": cfg_scale, "cfg_merge": cfg_merge,
            "sigma_shift": sigma_shift,
            "tiled": tiled, "tile_size": tile_size, "tile_stride": tile_stride,
            "sliding_window_size": sliding_window_size, "sliding_window_stride": sliding_window_stride,
        }
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)
        inputs_shared.pop("prompt")

        self.load_models_to_device(self.in_iteration_models)
        models = {name: getattr(self, name) for name in self.in_iteration_models}
        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
            noise_pred = self.model_fn(**models, **inputs_shared, **inputs_posi, timestep=timestep, scheduler=self.scheduler)
            inputs_shared["latents"] = self.scheduler.step(noise_pred, self.scheduler.timesteps[progress_id], inputs_shared["latents"])

        for unit in self.post_units:
            inputs_shared, _, _ = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)

        self.load_models_to_device(['vae'])
        video = self.vae.decode(inputs_shared["latents"], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        video = self.vae_output_to_video(video)
        self.load_models_to_device([])
        return video


# =============================================================================
#  Pipeline Units
# =============================================================================

class WanVideoUnit_ShapeChecker(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("height", "width", "num_frames"))

    def process(self, pipe: WanVideoPipeline, height, width, num_frames):
        height, width, num_frames = pipe.check_resize_height_width(height, width, num_frames)
        return {"height": height, "width": width, "num_frames": num_frames}


class WanVideoUnit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("height", "width", "num_frames", "seed", "rand_device", "vae"))

    def process(self, pipe: WanVideoPipeline, height, width, num_frames, seed, rand_device, vae):
        length = (num_frames - 1) // 4 + 1
        if getattr(pipe, "vae", None):
            vae = pipe.vae
        shape = (1, vae.model.z_dim, length, height // vae.upsampling_factor, width // vae.upsampling_factor)
        noise = pipe.generate_noise(shape, seed=seed, rand_device=rand_device)
        return {"noise": noise}


class WanVideoUnit_InputVideoEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("height", "width", "input_video", "noise", "tiled", "tile_size", "tile_stride", "num_frames", "source_input", "vae"),
        )

    def process(self, pipe: WanVideoPipeline, height, width, input_video, noise, tiled, tile_size, tile_stride, num_frames, vae, source_input=None):
        if getattr(pipe, "vae", None):
            vae = pipe.vae
        if source_input is not None:
            vae_source_input = pipe.preprocess_video([source_input[i] for i in range(min(num_frames, len(source_input)))])
            with torch.no_grad():
                vae_source_input = vae.encode(vae_source_input, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
        else:
            vae_source_input = None

        if input_video is None:
            return {"latents": noise, "vae_source_input": vae_source_input}
        input_video = pipe.preprocess_video(input_video)
        with torch.no_grad():
            input_latents = vae.encode(input_video, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
        if pipe.scheduler.training:
            return {"latents": noise, "input_latents": input_latents, "vae_source_input": vae_source_input}
        else:
            latents = pipe.scheduler.add_noise(input_latents, noise, timestep=pipe.scheduler.timesteps[0])
            return {"latents": latents, "vae_source_input": vae_source_input}


class WanVideoUnit_MLLMEmbedder(VicEditMLLMEmbedder):
    """Compatibility name; all variants use the same paper-aligned encoder."""


class WanVideoUnit_CfgMerger(PipelineUnit):
    def __init__(self):
        super().__init__(take_over=True)
        self.concat_tensor_names = ["context", "clip_feature", "y"]

    def process(self, pipe: WanVideoPipeline, inputs_shared, inputs_posi, inputs_nega):
        if not inputs_shared["cfg_merge"]:
            return inputs_shared, inputs_posi, inputs_nega
        for name in self.concat_tensor_names:
            tensor_posi = inputs_posi.get(name)
            tensor_nega = inputs_nega.get(name)
            tensor_shared = inputs_shared.get(name)
            if tensor_posi is not None and tensor_nega is not None:
                inputs_shared[name] = torch.concat((tensor_posi, tensor_nega), dim=0)
            elif tensor_shared is not None:
                inputs_shared[name] = torch.concat((tensor_shared, tensor_shared), dim=0)
        inputs_posi.clear()
        inputs_nega.clear()
        return inputs_shared, inputs_posi, inputs_nega


# =============================================================================
#  Temporal Tiler (长视频显存优化)
# =============================================================================

class TemporalTiler_BCTHW:
    def __init__(self):
        pass

    def build_1d_mask(self, length, left_bound, right_bound, border_width):
        x = torch.ones((length,))
        if border_width == 0:
            return x
        shift = 0.5
        if not left_bound:
            x[:border_width] = (torch.arange(border_width) + shift) / border_width
        if not right_bound:
            x[-border_width:] = torch.flip((torch.arange(border_width) + shift) / border_width, dims=(0,))
        return x

    def build_mask(self, data, is_bound, border_width):
        _, _, T, _, _ = data.shape
        t = self.build_1d_mask(T, is_bound[0], is_bound[1], border_width[0])
        mask = repeat(t, "T -> 1 1 T 1 1")
        return mask

    def run(self, model_fn, sliding_window_size, sliding_window_stride, computation_device, computation_dtype, model_kwargs, tensor_names, batch_size=None):
        tensor_names = [tn for tn in tensor_names if model_kwargs.get(tn) is not None]
        tensor_dict = {tn: model_kwargs[tn] for tn in tensor_names}
        B, C, T, H, W = tensor_dict[tensor_names[0]].shape
        if batch_size is not None:
            B *= batch_size
        data_device, data_dtype = tensor_dict[tensor_names[0]].device, tensor_dict[tensor_names[0]].dtype
        value = torch.zeros((B, C, T, H, W), device=data_device, dtype=data_dtype)
        weight = torch.zeros((1, 1, T, 1, 1), device=data_device, dtype=data_dtype)
        for t in range(0, T, sliding_window_stride):
            if t - sliding_window_stride >= 0 and t - sliding_window_stride + sliding_window_size >= T:
                continue
            t_ = min(t + sliding_window_size, T)
            model_kwargs.update({
                tn: tensor_dict[tn][:, :, t:t_, :].to(device=computation_device, dtype=computation_dtype)
                for tn in tensor_names
            })
            model_output = model_fn(**model_kwargs).to(device=data_device, dtype=data_dtype)
            mask = self.build_mask(
                model_output, is_bound=(t == 0, t_ == T),
                border_width=(sliding_window_size - sliding_window_stride,)
            ).to(device=data_device, dtype=data_dtype)
            value[:, :, t:t_, :, :] += model_output * mask
            weight[:, :, t:t_, :, :] += mask
        value /= weight
        model_kwargs.update(tensor_dict)
        return value


# =============================================================================
#  DiT Forward (核心去噪函数，无 ref_image 分支)
# =============================================================================

def model_fn_wan_video(
    dit: WanModel,
    vae_condition: ConditionalEmbedder = None,
    vae_source_input: Optional[torch.Tensor] = None,
    latents: torch.Tensor = None,
    timestep: torch.Tensor = None,
    context: torch.Tensor = None,
    sliding_window_size: Optional[int] = None,
    sliding_window_stride: Optional[int] = None,
    cfg_merge: bool = False,
    use_gradient_checkpointing: bool = False,
    use_gradient_checkpointing_offload: bool = False,
    control_camera_latents_input = None,
    scheduler: FlowMatchScheduler = None,
    **kwargs,
):
    # Sliding window for long videos
    if sliding_window_size is not None and sliding_window_stride is not None:
        model_kwargs = dict(dit=dit, latents=latents, timestep=timestep, context=context)
        return TemporalTiler_BCTHW().run(
            model_fn_wan_video, sliding_window_size, sliding_window_stride,
            latents.device, latents.dtype, model_kwargs=model_kwargs,
            tensor_names=["latents"], batch_size=2 if cfg_merge else 1
        )

    # Timestep embedding
    t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep))
    t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))
    x = latents

    # CFG batch expand
    if x.shape[0] != context.shape[0]:
        x = torch.concat([x] * context.shape[0], dim=0)
    if timestep.shape[0] != context.shape[0]:
        timestep = torch.concat([timestep] * context.shape[0], dim=0)

    # Source conditioning (加性注入)
    if vae_source_input is not None:
        vae_source_input = vae_condition(vae_source_input)
        x = dit.patchify(x, control_camera_latents_input)
        sigma = scheduler.get_sigma(timestep)
        x = x + vae_source_input * sigma
    else:
        x = dit.patchify(x, control_camera_latents_input)

    # Patchify + 3D RoPE
    f, h, w = x.shape[2:]
    x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()
    freqs = torch.cat([
        dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)

    # Transformer blocks
    def create_custom_forward(module):
        def custom_forward(*inputs):
            return module(*inputs)
        return custom_forward

    for block_id, block in enumerate(dit.blocks):
        if use_gradient_checkpointing_offload:
            with torch.autograd.graph.save_on_cpu():
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block), x, context, t_mod, freqs, use_reentrant=False)
        elif use_gradient_checkpointing:
            x = deepspeed.checkpointing.checkpoint(
                create_custom_forward(block), x, context, t_mod, freqs)
        else:
            x = block(x, context, t_mod, freqs)

    # Output head + unpatchify
    x = dit.head(x, t)
    x = dit.unpatchify(x, (f, h, w))
    return x
