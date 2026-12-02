"""Real tiny Qwen2.5-VL forward/backward; uses local processor, not full weights."""

import contextlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from transformers import AutoProcessor
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig

from diffsynth.models import mllm_encoder as module
from diffsynth.models.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration


class RealQwenSmokeTests(unittest.TestCase):
    def test_three_modalities_forward_and_backward(self):
        torch.manual_seed(42)
        root = Path(__file__).resolve().parents[1]
        processor = AutoProcessor.from_pretrained(
            root / "models/Qwen2.5-VL-3B-Instruct", local_files_only=True,
        )
        config = Qwen2_5_VLConfig(
            text_config=dict(
                hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                num_attention_heads=4, num_key_value_heads=2, vocab_size=152064,
                rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]},
            ),
            vision_config=dict(
                depth=1, hidden_size=32, intermediate_size=64, num_heads=4,
                out_hidden_size=32, fullatt_block_indexes=[0], window_size=56,
                patch_size=14, temporal_patch_size=2, spatial_merge_size=2,
            ),
        )
        config._attn_implementation = "eager"
        model = Qwen2_5_VLForConditionalGeneration(config).float()
        model.requires_grad_(False)
        with patch.object(module.Qwen2_5_VLForConditionalGeneration, "from_pretrained", return_value=model), \
                patch.object(module.AutoProcessor, "from_pretrained", return_value=processor), \
                contextlib.redirect_stdout(io.StringIO()):
            encoder = module.QwenVLMLLMEncoder(
                model_path="Qwen2.5-tiny-test", device="cpu", dtype=torch.float32,
                dit_dim=16, num_image_queries=2, num_video_queries=4,
                num_icl_queries=4, max_frames=2, max_object_token=64,
                max_pixels_per_frame=128 * 28 * 28,
            )
        for connector in (encoder.icl_connector, encoder.connetor):
            torch.nn.init.normal_(connector[2].weight, std=0.1)
        red, blue = Image.new("RGB", (56, 56), "red"), Image.new("RGB", (56, 56), "blue")
        for modality, reference in (
            ("si", red), ("ip", (red, blue)), ("vp", ([red, blue], [blue, red])),
        ):
            with self.subTest(modality=modality):
                encoder.zero_grad(set_to_none=True)
                result = encoder(
                    "Make it blue.", src_image=[red], icl_example=reference,
                    icl_modality=modality, logits_to_keep=1,
                )
                result.square().mean().backward()
                self.assertEqual(result.shape, (1, 8, 16))
                for parameter in (
                    encoder.icl_queries.q, encoder.icl_modality_embeddings[modality].q,
                    encoder.icl_instruction_queries.q, encoder.icl_query_modulator[2].weight,
                ):
                    self.assertGreater(parameter.grad.abs().sum().item(), 0)
                self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))


if __name__ == "__main__":
    unittest.main()
