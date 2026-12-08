"""Regressions for the single training entry point; never launch GPU training."""

import contextlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch

import train


ROOT = Path(__file__).resolve().parents[1]


class TrainingEntryTests(unittest.TestCase):
    def args(self, stage, *options):
        return train.configure_stage(train.training_parser().parse_args([
            "--stage", str(stage), *options,
        ]))

    def test_stage_defaults_preserve_paper_recipe(self):
        for stage in (1, 2, 3):
            with self.subTest(stage=stage):
                args = self.args(stage)
                self.assertEqual(args.trainable_models, "dit" if stage == 1 else train.CONTEXT_MODULES)
                self.assertEqual(args.num_epochs, 2 if stage == 1 else 4)
                self.assertEqual(args.learning_rate, 1e-5)
                self.assertEqual(args.lora_rank, 64)
                self.assertEqual(args.freeze_mllm, stage == 1)
                self.assertEqual(args.dit_lora_base_model, "dit" if stage == 3 else None)
                self.assertEqual(args.dit_lora_rank, 32)
                self.assertEqual(args.extra_inputs, "source_input")
                self.assertEqual(args.remove_prefix_in_ckpt, "pipe.")

    def test_stage_is_explicit_and_invalid_stage_is_rejected(self):
        for options in ([], ["--stage", "4"]):
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    train.training_parser().parse_args(options)

    def test_incompatible_freezing_and_dit_lora_are_rejected(self):
        for stage in (2, 3):
            with self.assertRaisesRegex(ValueError, "freeze_mllm"):
                self.args(stage, "--freeze_mllm")
        for stage in (1, 2):
            with self.assertRaisesRegex(ValueError, "DiT LoRA"):
                self.args(stage, "--dit_lora_base_model", "dit")

    def test_explicit_hyperparameters_are_preserved(self):
        args = self.args(3, "--num_epochs", "1", "--learning_rate", "2e-6")
        self.assertEqual(args.num_epochs, 1)
        self.assertEqual(args.learning_rate, 2e-6)

    def test_stage1_builds_real_unified_dataset_without_decoding_media(self):
        with tempfile.TemporaryDirectory(prefix="vicedit-training-") as directory:
            path = Path(directory) / "train.json"
            path.write_text(json.dumps([dict(prompt="edit", src_video="source.mp4", tgt_video="target.mp4")]))
            args = self.args(1, "--dataset_base_path", directory,
                             "--vid_dataset_metadata_path", str(path),
                             "--data_file_keys", "src_video,tgt_video")
            image, video, single = train.build_datasets(args)
            self.assertIsNone(image)
            self.assertIsNone(single)
            self.assertIsInstance(video, train.UnifiedDataset)
            self.assertEqual(len(video), 1)

    def test_stage2_and_3_keep_dataset_mixing(self):
        with tempfile.TemporaryDirectory(prefix="vicedit-training-") as directory:
            path = Path(directory) / "icl.json"
            path.write_text(json.dumps({task: [{}] for task in train.ICL_TASK_TYPES}))
            for stage in (2, 3):
                with self.subTest(stage=stage), contextlib.redirect_stdout(io.StringIO()):
                    args = self.args(stage, "--icl_metadata_path", str(path))
                    image, video, single = train.build_datasets(args)
                    self.assertIsNone(image)
                    self.assertIsInstance(video, torch.utils.data.ConcatDataset)
                    self.assertEqual([dataset.task_type for dataset in video.datasets], ["icl_pairs", "openve_icl"])
                    self.assertEqual(len(video), 2)
                    self.assertEqual(single.task_type, "icl_single")

    def test_invalid_task_selection_and_empty_dataset_fail_early(self):
        for tasks in ("", "unknown", "icl_single,icl_single"):
            with self.subTest(tasks=tasks), self.assertRaises(ValueError):
                train.build_datasets(self.args(2, "--icl_task_types", tasks))
        with tempfile.TemporaryDirectory(prefix="vicedit-training-") as directory:
            path = Path(directory) / "icl.json"
            path.write_text('{"icl_single": []}')
            with self.assertRaisesRegex(ValueError, "Empty ICL"):
                train.build_datasets(self.args(2, "--icl_metadata_path", str(path),
                                               "--icl_task_types", "icl_single"))

    def test_instruction_and_three_reference_types_share_preprocessing(self):
        source = [Image.new("RGB", (32, 32), "red")]
        target = [Image.new("RGB", (32, 32), "blue")]
        trainer = train.VicEditTrainingModule.__new__(train.VicEditTrainingModule)
        torch.nn.Module.__init__(trainer)
        trainer.pipe = SimpleNamespace(device="cpu", units=[])
        trainer.extra_inputs = ["source_input"]
        trainer.use_gradient_checkpointing = False
        trainer.use_gradient_checkpointing_offload = False
        trainer.max_timestep_boundary, trainer.min_timestep_boundary = 1., 0.
        data = dict(prompt="edit", src_video=source, tgt_video=target)
        prepared = trainer.forward_preprocess(data)
        self.assertIsNone(prepared["icl_example"])
        self.assertIs(prepared["source_input"], source)
        for task, modality in zip(train.ICL_TASK_TYPES, ("si", "ip", "vp")):
            before, after = (source, target) if modality == "vp" else (source[0], target[0])
            prepared = trainer.forward_preprocess({**data, "task_type": task,
                                                   "icl_src": before, "icl_tgt": after})
            self.assertEqual(prepared["icl_modality"], modality)
            self.assertEqual(prepared["is_video_icl"], modality == "vp")
            self.assertIs(prepared["source_input"], source)
            self.assertEqual(prepared["icl_example"], after if modality == "si" else (before, after))

    def launcher(self, *options, **env):
        environment = {key: value for key, value in os.environ.items()
                       if key not in {"NPROC_PER_NODE", "NUM_MACHINES", "MACHINE_RANK",
                                      "MASTER_ADDR", "STAGE1_CHECKPOINT", "STAGE2_CHECKPOINT",
                                      "KIWI_CHECKPOINT", "RESUME_CHECKPOINT", "OUTPUT_PATH"}}
        return subprocess.run(["bash", "scripts/train.sh", *options], cwd=ROOT,
                              env={**environment, **env}, capture_output=True, text=True, timeout=15)

    def test_launcher_dry_runs_all_stages_without_python_or_models(self):
        for stage in (1, 2, 3):
            with self.subTest(stage=stage):
                result = self.launcher("--stage", str(stage), "--dry-run",
                                       VICEDIT_PYTHON="/missing-python")
                self.assertEqual(result.returncode, 0, result.stderr)
                command = shlex.split(result.stdout.splitlines()[-1])
                self.assertIn("train.py", command)
                self.assertEqual(command[command.index("--stage") + 1], str(stage))
                args = train.training_parser().parse_args(command[command.index("train.py") + 1:])
                self.assertEqual(len(args.base_checkpoint), stage)

    def test_launcher_preserves_checkpoint_chain_and_extra_arguments(self):
        result = self.launcher("--stage", "3", "--dry-run", "--num_epochs", "1",
                               KIWI_CHECKPOINT="/kiwi.safetensors", STAGE1_CHECKPOINT="/stage1.safetensors",
                               STAGE2_CHECKPOINT="/stage2.safetensors", RESUME_CHECKPOINT="/resume.safetensors")
        self.assertEqual(result.returncode, 0, result.stderr)
        command = shlex.split(result.stdout.splitlines()[-1])
        args = train.training_parser().parse_args(command[command.index("train.py") + 1:])
        self.assertEqual(args.base_checkpoint, ["/kiwi.safetensors", "/stage1.safetensors", "/stage2.safetensors"])
        self.assertEqual(args.checkpoint, "/resume.safetensors")
        self.assertEqual(args.num_epochs, 1)

    def test_launcher_missing_checkpoint_fails_before_training(self):
        result = self.launcher("--stage", "3", "--check-only", KIWI_CHECKPOINT="/missing.safetensors",
                               VICEDIT_PYTHON="/missing-python")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Missing required", result.stderr)
        self.assertNotIn("command not found", result.stderr)

    def test_launcher_rejects_invalid_arguments(self):
        for options in ([], ["--stage", "4"], ["--stage", "2", "--smoke"],
                        ["--stage", "3", "--dry-run", "--check-only"]):
            with self.subTest(options=options):
                result = self.launcher(*options)
                self.assertEqual(result.returncode, 2)

    def test_main_launches_the_same_module_for_every_stage(self):
        for stage in (1, 2, 3):
            with self.subTest(stage=stage), patch.object(train, "build_datasets", return_value=(None, "video", None)), \
                    patch.object(train, "VicEditTrainingModule") as module, \
                    patch.object(train, "launch_mix_training_task") as launch:
                train.main(["--stage", str(stage)])
                self.assertEqual(module.call_args.kwargs["freeze_mllm"], stage == 1)
                self.assertIs(launch.call_args.kwargs["model"], module.return_value)
                self.assertEqual(launch.call_args.kwargs["args"].stage, stage)


if __name__ == "__main__":
    unittest.main()
