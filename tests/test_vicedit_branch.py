"""CPU regressions for VicEdit routing, MASD/DCI, and checkpoint compatibility.

Uses the actual encoder and vision preprocessing with a tiny stand-in MLLM.
No pretrained model weights, training data, GPU, or network access are required.
"""

import contextlib
import importlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch import nn
from transformers import BatchFeature, AutoTokenizer

from diffsynth.models import mllm_encoder as encoder_module
from diffsynth.models.mllm_encoder import QwenVLMLLMEncoder
from diffsynth.pipelines.vicedit_units import VicEditMLLMEmbedder
from diffsynth.trainers.utils import DiffusionTrainingModule
from diffsynth.utils import BasePipeline, PipelineUnitRunner


ROOT = Path(__file__).resolve().parents[1]


class TinyMLLM(nn.Module):
    def __init__(self, hidden_size=8):
        super().__init__()
        self.anchor = nn.Parameter(torch.ones(1))
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.q_proj = nn.Linear(hidden_size, hidden_size)
        self.query_calls = []

    @property
    def device(self):
        return self.anchor.device

    def forward(self, input_ids, learnable_query, **kwargs):
        self.query_calls.append(learnable_query)
        hidden = input_ids.float().unsqueeze(-1).expand(-1, -1, self.config.hidden_size).clone()
        mask = input_ids.eq(7).unsqueeze(-1).expand_as(hidden)
        hidden = hidden.masked_scatter(mask, learnable_query.unsqueeze(0)) * self.anchor
        return SimpleNamespace(hidden_states=(hidden,))


class TinyProcessor:
    def __init__(self):
        self.tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: 7)
        self.calls = []
        self.extra_query = 0

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        return "".join(
            part.get("text", "") for message in messages for part in message["content"]
        )

    def __call__(self, text, images, videos, **kwargs):
        count = text[0].count("<|object_ref_start|>") + self.extra_query
        self.calls.append({"messages": self.messages, "images": images or [], "videos": videos or []})
        # Two chat suffix tokens after the queries reproduce the old slicing bug.
        return BatchFeature({"input_ids": torch.tensor([[1] + [7] * count + [98, 99]])})


def make_encoder():
    model, processor = TinyMLLM(), TinyProcessor()
    with patch.object(encoder_module.Qwen2_5_VLForConditionalGeneration, "from_pretrained", return_value=model), \
            patch.object(encoder_module.AutoProcessor, "from_pretrained", return_value=processor), \
            contextlib.redirect_stdout(io.StringIO()):
        encoder = QwenVLMLLMEncoder(
            model_path="Qwen2.5-test", dtype=torch.float32, device="cpu", dit_dim=8,
            num_image_queries=2, num_video_queries=4, num_icl_queries=4,
            max_frames=4, max_object_token=64, max_pixels_per_frame=128 * 28 * 28,
        )
    return encoder


class VicEditBranchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.encoder = make_encoder()
        self.red = Image.new("RGB", (56, 56), "red")
        self.green = Image.new("RGB", (56, 56), "green")
        self.blue = Image.new("RGB", (56, 56), "blue")

    def test_single_image_is_one_image(self):
        self.encoder._forward_icl(self.red, "si")
        call = self.encoder.processor.calls[-1]
        self.assertEqual((len(call["images"]), len(call["videos"])), (1, 0))
        self.assertEqual(call["images"][0].getpixel((0, 0)), (255, 0, 0))

    def test_image_pair_is_two_images(self):
        self.encoder._forward_icl((self.red, self.blue), "ip")
        call = self.encoder.processor.calls[-1]
        self.assertEqual((len(call["images"]), len(call["videos"])), (2, 0))

    def test_video_pair_retains_temporal_frames(self):
        before, after = [self.red, self.green, self.blue], [self.blue, self.green, self.red]
        self.encoder._forward_icl((before, after), "vp")
        call = self.encoder.processor.calls[-1]
        self.assertEqual((len(call["images"]), len(call["videos"])), (0, 2))
        self.assertEqual(call["videos"][0].shape[0], 3)
        torch.testing.assert_close(call["videos"][0][0, :, 0, 0], torch.tensor([255., 0., 0.]))
        torch.testing.assert_close(call["videos"][0][-1, :, 0, 0], torch.tensor([0., 0., 255.]))
        self.assertEqual(len(before), 3)

    def test_video_sampling_honors_encoder_frame_limit(self):
        self.encoder.max_frames = 2
        self.encoder._forward_icl(([self.red, self.green, self.blue], [self.blue, self.green, self.red]), "vp")
        video = self.encoder.processor.calls[-1]["videos"][0]
        self.assertEqual(video.shape[0], 2)
        torch.testing.assert_close(video[-1, :, 0, 0], torch.tensor([0., 0., 255.]))

    def test_legacy_unpaired_image_is_single_reference(self):
        for example in ((None, self.red), (self.red, None), (self.red,)):
            with self.subTest(example_type=type(example)):
                modality, before, after = self.encoder.normalize_icl_example(example)
                self.assertEqual(modality, "si")
                self.assertIsNone(before)
                self.assertIs(after, self.red)

    def test_invalid_or_conflicting_references_fail(self):
        examples = [(None, None), ([self.red], None), (self.red, [self.blue])]
        for example in examples:
            with self.subTest(example=example):
                with self.assertRaises(ValueError):
                    self.encoder.normalize_icl_example(example)
        with self.assertRaises(ValueError):
            self.encoder.normalize_icl_example((self.red, self.blue), "si")
        with self.assertRaises(ValueError):
            self.encoder.normalize_icl_example(self.red, "vp")
        with self.assertRaises(ValueError):
            self.encoder.get_icl_visual_queries("unknown")

    def test_modality_queries_are_shared_base_plus_independent_offsets(self):
        base = self.encoder.icl_queries.q
        for modality in ("si", "ip", "vp"):
            torch.testing.assert_close(
                self.encoder.get_icl_visual_queries(modality),
                base + self.encoder.icl_modality_embeddings[modality].q,
            )
        self.assertFalse(torch.equal(self.encoder.get_icl_visual_queries("si"), self.encoder.get_icl_visual_queries("vp")))
        pointers = {self.encoder.icl_modality_embeddings[m].q.data_ptr() for m in ("si", "ip", "vp")}
        self.assertEqual(len(pointers), 3)

    def test_query_features_exclude_chat_suffix(self):
        _, raw = self.encoder._forward_icl(self.red, "si")
        torch.testing.assert_close(raw[0], self.encoder.get_icl_visual_queries("si"))
        self.assertEqual(raw.shape, (1, 4, 8))

    def test_query_placeholder_count_is_validated(self):
        self.encoder.processor.extra_query = 1
        with self.assertRaisesRegex(ValueError, "placeholders"):
            self.encoder._forward_icl(self.red)

    def test_checkpointing_path_returns_final_hidden_tensor(self):
        self.encoder.gradient_checkpointing = True
        with patch.object(encoder_module.deepspeed.checkpointing, "checkpoint", side_effect=lambda fn, *args, **kwargs: fn(*args, **kwargs)):
            _, raw = self.encoder._forward_icl(self.red)
        self.assertEqual(raw.shape, (1, 4, 8))
        raw.sum().backward()
        self.assertIsNotNone(self.encoder.icl_queries.q.grad)

    def test_dci_uses_visual_queries_not_instance_hidden_states(self):
        nn.init.normal_(self.encoder.icl_query_modulator[2].weight, std=0.1)
        expected = self.encoder.icl_instruction_queries.q + self.encoder.icl_query_modulator(
            self.encoder.get_icl_visual_queries("si")
        )
        for reference in (self.red, self.blue):
            self.encoder("edit", src_image=[self.green], icl_example=reference, icl_modality="si")
            actual = self.encoder.model.query_calls[-1]
            torch.testing.assert_close(actual, expected)
            self.assertEqual(actual.shape, (4, 8))
            instruction_call = self.encoder.processor.calls[-1]
            self.assertEqual((len(instruction_call["images"]), len(instruction_call["videos"])), (0, 0))

    def test_fusion_keeps_both_unequal_length_sequences(self):
        visual, instruction = torch.ones(1, 4, 8), torch.full((1, 2, 8), 2.)
        result = self.encoder.fuse_contexts(visual, instruction)
        self.assertEqual(result.shape, (1, 6, 8))
        torch.testing.assert_close(result[:, :4], visual)
        torch.testing.assert_close(result[:, 4:], instruction)

    def test_dual_path_gradients_reach_selected_modality_and_base(self):
        for connector in (self.encoder.icl_connector, self.encoder.connetor):
            nn.init.normal_(connector[2].weight, std=0.1)
        result = self.encoder("edit", src_image=[self.green], icl_example=self.red, icl_modality="si")
        self.assertEqual(result.shape, (1, 8, 8))
        result.square().sum().backward()
        for parameter in (self.encoder.icl_queries.q, self.encoder.icl_modality_embeddings["si"].q,
                          self.encoder.icl_instruction_queries.q, self.encoder.icl_query_modulator[2].weight):
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        self.assertIsNone(self.encoder.icl_modality_embeddings["ip"].q.grad)
        self.assertIsNone(self.encoder.icl_modality_embeddings["vp"].q.grad)

    def test_shift_hidden_layer_can_learn_after_zero_initialized_output(self):
        optimizer = torch.optim.SGD(self.encoder.icl_query_modulator.parameters(), lr=0.1)
        queries = self.encoder.get_icl_visual_queries("si").detach()
        self.encoder.icl_query_modulator(queries).sum().backward()
        optimizer.step()
        optimizer.zero_grad()
        self.encoder.icl_query_modulator(queries).sum().backward()
        self.assertGreater(self.encoder.icl_query_modulator[0].weight.grad.abs().sum().item(), 0)

    def test_instruction_only_queries_remain_compatible(self):
        result = self.encoder("edit", src_image=[self.red])
        self.assertEqual(result.shape, (1, 2, 8))
        torch.testing.assert_close(self.encoder.model.query_calls[-1], self.encoder.image_queries.q)

    def test_kiwi_initializes_only_missing_vic_query_banks(self):
        video = torch.full_like(self.encoder.video_queries.q, 0.3)
        self.encoder.load_state_dict({"video_queries.q": video}, strict=False)
        torch.testing.assert_close(self.encoder.icl_queries.q, video)
        torch.testing.assert_close(self.encoder.icl_instruction_queries.q, video)

    def test_trained_vic_queries_survive_checkpoint_restore(self):
        state = self.encoder.state_dict()
        state["icl_queries.q"] = torch.full_like(state["icl_queries.q"], 0.7)
        state["icl_instruction_queries.q"] = torch.full_like(state["icl_instruction_queries.q"], 0.8)
        restored = make_encoder()
        restored.load_state_dict(state)
        torch.testing.assert_close(restored.icl_queries.q, state["icl_queries.q"])
        torch.testing.assert_close(restored.icl_instruction_queries.q, state["icl_instruction_queries.q"])
        for m in ("si", "ip", "vp"):
            torch.testing.assert_close(restored.icl_modality_embeddings[m].q, state[f"icl_modality_embeddings.{m}.q"])

    def test_legacy_icl_checkpoint_warns_and_preserves_base(self):
        base = torch.full_like(self.encoder.icl_queries.q, 0.9)
        with self.assertWarnsRegex(UserWarning, "Legacy ICL"):
            self.encoder.load_state_dict({"icl_queries.q": base}, strict=False)
        torch.testing.assert_close(self.encoder.icl_queries.q, base)
        for m in ("si", "ip", "vp"):
            self.assertEqual(self.encoder.icl_modality_embeddings[m].q.count_nonzero().item(), 0)

    def test_all_pipeline_variants_use_shared_entrypoint(self):
        for variant in ("wan_video_icl", "wan_video_icl_v2", "wan_video_icl_try"):
            module = importlib.import_module(f"diffsynth.pipelines.{variant}")
            self.assertTrue(issubclass(module.WanVideoUnit_MLLMEmbedder, VicEditMLLMEmbedder))
            pipe = SimpleNamespace(mllm=self.encoder, load_models_to_device=lambda names: None)
            result, _, _ = PipelineUnitRunner()(
                module.WanVideoUnit_MLLMEmbedder(), pipe,
                {"prompt": "edit", "src_video": [self.green], "icl_example": self.red, "icl_modality": "si"}, {}, {},
            )
            self.assertEqual(result["context"].shape, (1, 8, 8))

    def test_all_dataset_variants_keep_true_single_image(self):
        for name in ("train_icl", "train_icl_v2", "train_icl_try"):
            module = importlib.import_module(name)
            dataset = module.ICLDataset.__new__(module.ICLDataset)
            dataset.load_video = lambda path: [self.green]
            dataset.load_image = lambda path: self.red
            dataset._check_paired_size = lambda before, after: None
            data = dataset._process_icl_single({"src_video": "src", "tgt_video": "tgt", "icl_image_path": "reference"})
            self.assertIsNone(data["icl_src"])
            self.assertIs(data["icl_tgt"], self.red)
            self.assertEqual(data["icl_modality"], "si")
            trainer = module.ICLTrainingModule.__new__(module.ICLTrainingModule)
            nn.Module.__init__(trainer)
            trainer.pipe = SimpleNamespace(device="cpu", units=[])
            trainer.extra_inputs = ["source_input"]
            trainer.use_gradient_checkpointing = False
            trainer.use_gradient_checkpointing_offload = False
            trainer.max_timestep_boundary, trainer.min_timestep_boundary = 1., 0.
            prepared = trainer.forward_preprocess(data)
            self.assertIs(prepared["icl_example"], self.red)
            self.assertEqual(prepared["icl_modality"], "si")

    def test_stage1_freezes_even_initialized_mllm_lora(self):
        pipe = BasePipeline(device="cpu", torch_dtype=torch.float32)
        pipe.mllm, pipe.dit, pipe.vae_condition = self.encoder, nn.Linear(8, 8), nn.Linear(8, 8)
        pipe.scheduler = SimpleNamespace(set_timesteps=lambda *args, **kwargs: None)
        trainer = DiffusionTrainingModule()
        trainer.switch_pipe_to_training_mode(
            pipe, "dit", "mllm.model.model.language_model", "q_proj", 2, freeze_mllm=True,
        )
        self.assertTrue(any("lora_" in name for name, _ in pipe.mllm.named_parameters()))
        self.assertTrue(all(not p.requires_grad for p in pipe.mllm.parameters()))
        self.assertTrue(all(p.requires_grad for p in pipe.dit.parameters()))
        self.assertTrue(all(not p.requires_grad for p in pipe.vae_condition.parameters()))

    def test_base_and_resume_checkpoint_overlays(self):
        from safetensors.torch import save_file
        pipe = BasePipeline(device="cpu", torch_dtype=torch.float32)
        pipe.mllm = self.encoder
        pipe.scheduler = SimpleNamespace(set_timesteps=lambda *args, **kwargs: None)
        base = torch.full_like(self.encoder.video_queries.q, 0.2)
        learned = torch.full_like(self.encoder.icl_queries.q, 0.6)
        with tempfile.TemporaryDirectory(prefix="vicedit-test-") as directory:
            base_path, resume_path = str(Path(directory) / "base.safetensors"), str(Path(directory) / "resume.safetensors")
            save_file({"mllm.video_queries.q": base}, base_path)
            save_file({"mllm.icl_queries.q": learned, **{
                f"mllm.icl_modality_embeddings.{m}.q": self.encoder.icl_modality_embeddings[m].q.detach().clone()
                for m in ("si", "ip", "vp")
            }}, resume_path)
            with contextlib.redirect_stdout(io.StringIO()):
                DiffusionTrainingModule().switch_pipe_to_training_mode(
                    pipe, "mllm.icl_queries", None, "", 2,
                    base_checkpoint=[base_path], checkpoint=resume_path,
                )
        torch.testing.assert_close(pipe.mllm.icl_queries.q, learned)

    def test_stage3_loads_full_dit_weights_into_lora_base_layers(self):
        from safetensors.torch import save_file
        pipe = BasePipeline(device="cpu", torch_dtype=torch.float32)
        pipe.mllm = self.encoder
        pipe.dit = nn.Module()
        pipe.dit.q_proj = nn.Linear(8, 8)
        pipe.scheduler = SimpleNamespace(set_timesteps=lambda *args, **kwargs: None)
        weight = torch.full((8, 8), 0.4)
        with tempfile.TemporaryDirectory(prefix="vicedit-test-") as directory:
            path = str(Path(directory) / "stage1.safetensors")
            save_file({"dit.q_proj.weight": weight}, path)
            with contextlib.redirect_stdout(io.StringIO()):
                DiffusionTrainingModule().switch_pipe_to_training_mode(
                    pipe, "mllm.icl_queries", None, "", 2, checkpoint=path,
                    dit_lora_base_model="dit", dit_lora_target_modules="q_proj", dit_lora_rank=2,
                )
        torch.testing.assert_close(pipe.dit.q_proj.base_layer.weight, weight)
        self.assertFalse(pipe.dit.q_proj.base_layer.weight.requires_grad)
        self.assertTrue(pipe.dit.q_proj.lora_A["default"].weight.requires_grad)

    def test_inference_merges_mllm_and_dit_lora_with_correct_prefixes(self):
        from safetensors.torch import save_file
        import infer_icl_v2 as inference
        pipe = BasePipeline(device="cpu", torch_dtype=torch.float32)
        pipe.mllm = self.encoder
        pipe.dit = nn.Module()
        pipe.dit.q_proj = nn.Linear(8, 8, bias=False)
        state = {f"mllm.icl_modality_embeddings.{m}.q": self.encoder.icl_modality_embeddings[m].q.detach().clone()
                 for m in ("si", "ip", "vp")}
        targets = ("mllm.model.model.language_model.q_proj", "dit.q_proj")
        before = {target: pipe.get_submodule(target).weight.detach().clone() for target in targets}
        for target in targets:
            state[target + ".lora_A.default.weight"] = torch.ones(2, 8)
            state[target + ".lora_B.default.weight"] = torch.full((8, 2), 0.1)
        with tempfile.TemporaryDirectory(prefix="vicedit-test-") as directory:
            path = str(Path(directory) / "vic.safetensors")
            save_file(state, path)
            with contextlib.redirect_stdout(io.StringIO()):
                inference._load_checkpoint(pipe, path, "cpu")
        for target in targets:
            torch.testing.assert_close(pipe.get_submodule(target).weight, before[target] + 0.2)

    def test_inference_resolves_single_image_without_source_frame(self):
        import infer_icl_v2 as inference
        with patch.object(inference, "load_image", return_value=self.red):
            self.assertIs(inference.resolve_icl_example("reference.webp", ""), self.red)
        with self.assertRaises(ValueError):
            inference.resolve_icl_example("before.mp4", "")

    def test_real_tokenizer_query_positions_have_chat_suffix(self):
        tokenizer = AutoTokenizer.from_pretrained(ROOT / "models/Qwen2.5-VL-3B-Instruct", local_files_only=True)
        messages = [{"role": "user", "content": [{"type": "text", "text": "<|object_ref_start|>" * 4}]}]
        ids = tokenizer(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))["input_ids"]
        query_id = tokenizer.convert_tokens_to_ids("<|object_ref_start|>")
        self.assertEqual(ids.count(query_id), 4)
        self.assertNotEqual(ids[-1], query_id)
        self.assertLess(ids[-4:].count(query_id), 4)


if __name__ == "__main__":
    unittest.main()
