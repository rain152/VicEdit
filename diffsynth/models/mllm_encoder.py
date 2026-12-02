import torch
import torch.nn as nn
import warnings
from transformers import AutoProcessor
from diffsynth.models.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
from diffsynth.models.modeling_qwen3_vl import Qwen3VLForConditionalGeneration
from diffsynth.models.qwen_vl_utils import process_vision_info
import deepspeed
DEBUG = False

class QueryVector(nn.Module):
    def __init__(self, num_query, dim, dtype=torch.bfloat16, device="cuda"):
        super().__init__()
        if min(num_query, dim) <= 0:
            raise ValueError("Query count and hidden size must be positive.")
        self.q = nn.Parameter(torch.randn(num_query, dim, dtype=dtype, device=device)*0.02)

    def forward(self):
        return self.q

class QwenVLMLLMEncoder(torch.nn.Module):
    def __init__(self, 
        model_path="Qwen/Qwen2.5-VL-3B-Instruct", 
        dtype=torch.bfloat16,
        device="cuda",
        dit_dim=3072,
        num_image_queries = 256,
        num_video_queries = 512,
        num_icl_queries = 512,
        max_object_token = 512,
        max_frames = 16,
        max_pixels_per_frame = 512*512,
        gradient_checkpointing = False
        ):
        super().__init__()
        if min(num_image_queries, num_video_queries, num_icl_queries, max_frames) <= 0:
            raise ValueError("Query counts and max_frames must be positive.")
        if "Qwen2.5" in model_path:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path, torch_dtype=dtype, device_map=device
            )
            hidden_size = self.model.config.hidden_size
        elif "Qwen3" in model_path:
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_path, torch_dtype=dtype, device_map=device
            )
            hidden_size = self.model.config.text_config.hidden_size
        else:
            raise ValueError(f"model_path {model_path} is not supported.")
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.num_image_queries = num_image_queries
        self.num_video_queries = num_video_queries
        self.num_icl_queries = num_icl_queries
        self.max_object_token = max_object_token
        self.model.model.num_image_queries = self.num_image_queries
        self.model.num_image_queries = self.num_image_queries
        self.model.model.num_video_queries = self.num_video_queries
        self.model.num_video_queries = self.num_video_queries
        self.image_queries = QueryVector(self.num_image_queries, hidden_size, dtype=dtype, device=device)
        self.video_queries = QueryVector(self.num_video_queries, hidden_size, dtype=dtype, device=device)
        self.icl_queries = QueryVector(self.num_icl_queries, hidden_size, dtype=dtype, device=device)
        # MASD: Q_vis = Q_base + E_m, with one N x d offset per reference modality.
        # Keep icl_queries as Q_base so existing ICL checkpoints remain loadable.
        self.icl_modality_embeddings = nn.ModuleDict({
            modality: QueryVector(self.num_icl_queries, hidden_size, dtype=dtype, device=device)
            for modality in ("si", "ip", "vp")
        })
        # DCI uses the same number of instruction and visual queries in ICL mode.
        # The original image/video queries are retained for instruction-only editing.
        self.icl_instruction_queries = QueryVector(self.num_icl_queries, hidden_size, dtype=dtype, device=device)
        self.max_frames = max_frames
        self.max_pixels_per_frame = max_pixels_per_frame
        self.gradient_checkpointing = gradient_checkpointing
        # ---- Instruction path connector (original Kiwi-Edit) ----
        self.connetor = nn.Sequential(
            nn.Linear(hidden_size, dit_dim, dtype=dtype),
            nn.GELU(approximate='tanh'),
            nn.Linear(dit_dim, dit_dim, dtype=dtype),
        ).to(device)
        nn.init.zeros_(self.connetor[2].weight)
        nn.init.zeros_(self.connetor[2].bias)

        self.ref_connector = nn.Sequential(
            nn.Linear(hidden_size, dit_dim, dtype=dtype),
            nn.GELU(approximate='tanh'),
            nn.Linear(dit_dim, dit_dim, dtype=dtype),
        ).to(device)
        nn.init.zeros_(self.ref_connector[2].weight)
        nn.init.zeros_(self.ref_connector[2].bias)

        # ---- ICL path connector ----
        self.icl_connector = nn.Sequential(
            nn.Linear(hidden_size, dit_dim, dtype=dtype),
            nn.GELU(approximate='tanh'),
            nn.Linear(dit_dim, dit_dim, dtype=dtype),
        ).to(device)
        nn.init.zeros_(self.icl_connector[2].weight)
        nn.init.zeros_(self.icl_connector[2].bias)

        # ---- DCI: Delta_inst = MLP_shift(Q_vis), not a pooled visual hidden state ----
        self.icl_query_modulator = nn.Sequential(
            nn.Linear(hidden_size, hidden_size, dtype=dtype),
            nn.GELU(approximate='tanh'),
            nn.Linear(hidden_size, hidden_size, dtype=dtype),
        ).to(device)
        # Zero-init so training starts with no modulation (identity-like behavior)
        # Only zero the output layer; zeroing both layers prevents the hidden
        # weights from receiving gradients and makes the shift content-independent.
        nn.init.zeros_(self.icl_query_modulator[2].weight)
        nn.init.zeros_(self.icl_query_modulator[2].bias)

        self.system_prompt = "You will be given an image and instruction. Please describe the content of the image in detail based on instruction in your own words."
        self.icl_system_prompt = "Understand the visual editing guidance in the reference. A single image specifies appearance; before/after image or video pairs specify an editing transformation."
        print(model_path,
            "max_frames:", self.max_frames,
            "max_pixels_per_frame:", self.max_pixels_per_frame,
            "\nInstruction Connector:\n", self.connetor, 
            "\nICL Connector:\n", self.icl_connector,
            "\nSys Prompt:\n", self.system_prompt, 
            "\nICL Sys Prompt:\n", self.icl_system_prompt,
            "\nNum Image Queries:", self.num_image_queries,
            "\nNum Video Queries:", self.num_video_queries,
            "\nNum ICL Queries:", self.num_icl_queries)

    def _run_mllm(self, messages, input_query, **kwargs):
        if input_query.ndim != 2:
            raise ValueError(f"Expected query shape [N, d], got {tuple(input_query.shape)}")
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device, dtype=torch.bfloat16)
        query_token_id = self.processor.tokenizer.convert_tokens_to_ids("<|object_ref_start|>")
        query_mask = inputs["input_ids"].eq(query_token_id)
        num_queries = input_query.shape[0]
        if not torch.all(query_mask.sum(dim=1) == num_queries):
            raise ValueError("The number of query placeholders does not match the learnable queries.")
        if self.gradient_checkpointing:
            def create_custom_forward(module):
                def custom_forward(inputs, input_query, **forward_kwargs):
                    raw_out = module(
                        **inputs,
                        learnable_query=input_query,
                        output_attentions=False, 
                        output_hidden_states=True,
                        return_dict=True,
                        **forward_kwargs
                    )
                    return raw_out.hidden_states[-1]
                return custom_forward
            checkpoint_output = deepspeed.checkpointing.checkpoint(
                create_custom_forward(self.model),
                inputs,
                input_query,
                **kwargs
            )
            hidden_states = checkpoint_output
        else:
            outputs = self.model(
                **inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
                learnable_query=input_query,
                **kwargs,
            )
            hidden_states = outputs.hidden_states[-1]
        # Chat templates append end-of-message tokens after the queries. Select
        # query positions explicitly rather than including those suffix tokens.
        learnable_query_features = hidden_states[query_mask].reshape(
            hidden_states.shape[0], num_queries, hidden_states.shape[-1]
        )
        return hidden_states, learnable_query_features, inputs

    # -----------------------------------------------------------------
    #  Path A: Instruction understanding (original Kiwi-Edit path)
    # -----------------------------------------------------------------
    def _forward_instruct(self, instruction, src_image=None, src_video=None, icl_visual_queries=None, **kwargs):
        """
        Path A (Kiwi-Edit): encodes prompt + src_video/image → context_kiwi.
        Pure instruction understanding, no ICL example or ref image.

        In ICL mode, Q'_inst = Q_inst + MLP_shift(Q_vis). The shift is shared
        by references of the same modality, as specified in the paper.
        """
        is_video = src_video is not None
        if src_image is None and src_video is None and icl_visual_queries is None:
            raise ValueError("A source image or video is required.")
        system_prompt = {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]}

        if icl_visual_queries is not None:
            input_query = self.icl_instruction_queries().to(self.model.device)
            if icl_visual_queries.shape != input_query.shape:
                raise ValueError("DCI requires matching visual and instruction query shapes.")
            input_query = input_query + self.icl_query_modulator(icl_visual_queries)
        else:
            input_query = (self.video_queries() if is_video else self.image_queries()).to(self.model.device)
        num_queries = input_query.shape[0]

        if icl_visual_queries is not None:
            # Paper DCI extracts instruction context from text only. The source
            # video is conditioned separately through its VAE/DiT embedding.
            messages = [
                {"role": "system", "content": [{"type": "text", "text": "Understand the requested video edit and extract its task-level direction."}]},
                {"role": "user", "content": [
                    {"type": "text", "text": instruction},
                    {"type": "text", "text": "<|object_ref_start|>" * num_queries},
                ]},
            ]
        elif is_video:
            if DEBUG: print("Instruction Video Edit Mode / Num Query:", num_queries)
            video_data = {"type": "video", "video": src_video, 'max_frames': self.max_frames}
            if self.max_pixels_per_frame:
                video_data['max_pixels'] = self.max_pixels_per_frame
            messages = [
                system_prompt,
                {"role": "user", "content": [
                    video_data,
                    {"type": "text", "text": instruction},
                    {"type": "text", "text": "<|object_ref_start|>" * num_queries},
                ]}
            ]
        else:
            if DEBUG: print("Image Edit Mode / Num Query:", num_queries)
            messages = [
                system_prompt,
                {"role": "user", "content": [
                    {"type": "image", "image": src_image[0] if isinstance(src_image, (list, tuple)) else src_image},
                    {"type": "text", "text": instruction},
                    {"type": "text", "text": "<|object_ref_start|>" * num_queries},
                ]}
            ]

        hidden_states, learnable_query_features, inputs = self._run_mllm(messages, input_query, **kwargs)
        learnable_query_features = self.connetor(learnable_query_features)
        return learnable_query_features

    # -----------------------------------------------------------------
    #  Path B: ICL example understanding (new ICL-only path)
    # -----------------------------------------------------------------
    @staticmethod
    def normalize_icl_example(icl_example, icl_modality=None):
        """Return (si/ip/vp, before, after), accepting the legacy pair interface."""
        aliases = {
            "si": "si", "single_image": "si", "icl_single": "si",
            "ip": "ip", "image_pair": "ip", "icl_pairs": "ip",
            "vp": "vp", "video_pair": "vp", "openve_icl": "vp",
        }
        if icl_modality is not None:
            try:
                icl_modality = aliases[icl_modality.lower()]
            except (KeyError, AttributeError):
                raise ValueError(f"Unknown ICL reference modality: {icl_modality}") from None

        def is_video(value):
            if isinstance(value, (list, tuple)):
                return len(value) > 0
            return isinstance(value, str) and value.lower().split("?")[0].endswith(
                (".mp4", ".avi", ".mov", ".webm", ".mkv")
            )

        if icl_example is None:
            raise ValueError("An ICL reference is required.")
        if isinstance(icl_example, (list, tuple)):
            if len(icl_example) == 1:
                before, after = None, icl_example[0]
            elif len(icl_example) == 2:
                before, after = icl_example
            else:
                raise ValueError("An ICL reference must be a single image or a before/after pair.")
        else:
            before, after = None, icl_example

        if before is None or after is None:
            reference = after if before is None else before
            if reference is None or is_video(reference):
                raise ValueError("Single-image guidance requires one image, not an unpaired video.")
            if icl_modality not in (None, "si"):
                raise ValueError("Image-pair and video-pair guidance require both before and after.")
            return "si", None, reference

        detected = "vp" if is_video(before) and is_video(after) else "ip"
        if is_video(before) != is_video(after):
            raise ValueError("The before/after references must have the same media type.")
        if icl_modality is not None and icl_modality != detected:
            raise ValueError(f"Reference data is {detected}, but modality is {icl_modality}.")
        return detected, before, after

    def get_icl_visual_queries(self, modality):
        """MASD: one shared base plus the selected modality's N x d offset."""
        if modality not in self.icl_modality_embeddings:
            raise ValueError(f"Unknown ICL reference modality: {modality}")
        return (self.icl_queries() + self.icl_modality_embeddings[modality]()).to(self.model.device)

    def _icl_media(self, value, modality):
        if modality == "vp":
            if isinstance(value, (list, tuple)):
                if not value:
                    raise ValueError("Video references must contain at least one frame.")
                # fetch_video's list path otherwise uses its own global frame limit.
                indices = torch.linspace(0, len(value) - 1, min(len(value), self.max_frames)).round().long()
                value = [value[int(index)] for index in indices]
            media = {"type": "video", "video": value, "max_frames": self.max_frames}
            if self.max_pixels_per_frame:
                media["max_pixels"] = self.max_pixels_per_frame
            return media
        return {"type": "image", "image": value, "max_pixels": 28 * 28 * self.max_object_token}

    def _forward_icl(self, icl_example, icl_modality=None, **kwargs):
        """Encode true single-image, image-pair, or video-pair reference guidance."""
        modality, before, after = self.normalize_icl_example(icl_example, icl_modality)
        input_query = self.get_icl_visual_queries(modality)
        if modality == "si":
            content = [
                {"type": "text", "text": "Reference appearance image:"},
                self._icl_media(after, modality),
            ]
        else:
            content = [
                {"type": "text", "text": "Editing example - before:"},
                self._icl_media(before, modality),
                {"type": "text", "text": "Editing example - after:"},
                self._icl_media(after, modality),
            ]
        content.append({"type": "text", "text": "<|object_ref_start|>" * self.num_icl_queries})
        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.icl_system_prompt}]},
            {"role": "user", "content": content},
        ]
        _, query_features, _ = self._run_mllm(messages, input_query, **kwargs)
        return self.icl_connector(query_features), query_features

    @staticmethod
    def fuse_contexts(visual_context, instruction_context):
        """DCI concatenates both sequences; equal sequence lengths are not required."""
        if visual_context.ndim != 3 or instruction_context.ndim != 3:
            raise ValueError("Contexts must have shape [batch, tokens, hidden].")
        if (visual_context.shape[0] != instruction_context.shape[0]
                or visual_context.shape[2] != instruction_context.shape[2]):
            raise ValueError("Context batch sizes and hidden dimensions must match.")
        return torch.cat([visual_context, instruction_context], dim=1)

    def forward(
        self, instruction, src_image=None, src_video=None, ref_image=None,
        icl_example=None, icl_modality=None, is_video_icl=False, **kwargs
    ):
        """Paper MASD + DCI, or the original instruction-only editing path."""
        if ref_image is not None:
            raise ValueError("Pass single-image guidance as icl_example, not ref_image.")
        if icl_example is None:
            if icl_modality is not None or is_video_icl:
                raise ValueError("An ICL modality was specified without an ICL reference.")
            return self._forward_instruct(
                instruction, src_image=src_image, src_video=src_video, **kwargs
            )
        if is_video_icl:
            if icl_modality not in (None, "vp", "video_pair", "openve_icl"):
                raise ValueError("is_video_icl conflicts with icl_modality.")
            icl_modality = "vp"
        modality, _, _ = self.normalize_icl_example(icl_example, icl_modality)
        visual_queries = self.get_icl_visual_queries(modality)
        visual_context, _ = self._forward_icl(icl_example, modality, **kwargs)
        instruction_context = self._forward_instruct(
            instruction, src_image=src_image, src_video=src_video,
            icl_visual_queries=visual_queries, **kwargs
        )
        return self.fuse_contexts(visual_context, instruction_context)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys,
        unexpected_keys, error_msgs
    ):
        # Initialize missing query banks from Kiwi only when absent. Never overwrite
        # learned Vic queries when resuming from a Stage 2/3 checkpoint.
        video_key = prefix + "video_queries.q"
        base_key = prefix + "icl_queries.q"
        legacy_icl = base_key in state_dict
        source = state_dict.get(video_key, self.video_queries.q.detach())
        if video_key in state_dict or legacy_icl:
            for name in ("icl_queries", "icl_instruction_queries"):
                key = prefix + name + ".q"
                if key not in state_dict:
                    value = getattr(self, name).q.detach().clone()
                    count = min(value.shape[0], source.shape[0])
                    value[:count].copy_(source[:count].to(value))
                    state_dict[key] = value
        if legacy_icl:
            missing_offsets = [
                prefix + f"icl_modality_embeddings.{modality}.q"
                for modality in ("si", "ip", "vp")
                if prefix + f"icl_modality_embeddings.{modality}.q" not in state_dict
            ]
            if missing_offsets:
                warnings.warn(
                    "Legacy ICL checkpoint has no MASD modality offsets; initializing "
                    "missing offsets to zero. Three-modality MASD/DCI requires retraining.",
                    UserWarning,
                )
                for key in missing_offsets:
                    state_dict[key] = torch.zeros_like(self.icl_queries.q)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys,
            unexpected_keys, error_msgs
        )

    @staticmethod
    def state_dict_converter():
        return QwenImageTextEncoderStateDictConverter()

class QwenImageTextEncoderStateDictConverter():
    def __init__(self):
        pass
    def from_diffusers(self, state_dict):
        state_dict_ = {}
        for k, v in state_dict.items():
            if k.startswith("visual."):
                k = "model." + k
            elif k.startswith("model."):
                k = k.replace("model.", "model.language_model.")
            state_dict_[k] = v
        return state_dict_

