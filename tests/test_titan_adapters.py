"""CPU checks for the external recipe and validation ordering."""

import asyncio
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

try:
    import torchtitan  # noqa: F401
except ModuleNotFoundError as error:
    if error.name != "torchtitan":
        raise
    raise unittest.SkipTest(
        "Install the pinned TitanRL environment to test its adapters."
    )

from torchtitan.rl.controller.controller import Controller

from lab.controller import LabController
from lab.recipe import grpo, opd
from lab.tasks import make_puzzle
from lab.titan import AllRolloutsFilter, PuzzleDataset


class TitanAdapterTests(unittest.TestCase):
    def test_prism_prefix_is_identical_in_both_runtimes_and_masked_by_the_trainer(self):
        import numpy as np
        from torchtitan.components.tokenizer import HuggingFaceTokenizer
        from torchtitan.rl.trainer.training_sample_builder import TrainingSampleBuilder
        from transformers import AutoTokenizer

        from lab.inference import rendered_prompt
        from lab.tasks import PRISM_PREFILL

        assets = Path(os.getenv("LAB_MODELS", "models")) / "Qwen3-1.7B"
        if not (assets / "tokenizer.json").is_file():
            self.skipTest("Requires the pinned tokenizer")
        self.assertFalse(any(c.isdigit() for c in PRISM_PREFILL))
        hf = AutoTokenizer.from_pretrained(assets, local_files_only=True)
        tokenizer = HuggingFaceTokenizer(tokenizer_path=str(assets))
        cue = hf.encode(PRISM_PREFILL, add_special_tokens=False)
        with patch.dict(os.environ, {"LAB_TASK": "prism"}):
            for config in (grpo(), opd()):
                renderer = config.renderer.build(tokenizer=tokenizer)
                for i in range(4):
                    puzzle = make_puzzle("prism", "play", i)
                    messages = [{"role": "user", "content": puzzle["prompt"]}]
                    rendered = renderer.render(messages, add_generation_prompt=True)
                    prompt = rendered.token_ids
                    self.assertEqual(
                        prompt,
                        hf.encode(
                            rendered_prompt(hf, puzzle), add_special_tokens=False
                        ),
                    )
                    self.assertEqual(prompt[-len(cue) :], cue)
                    self.assertEqual(len(rendered.message_indices), len(prompt))
                    self.assertEqual(len(rendered.sampled_mask), len(prompt))
                    self.assertFalse(any(rendered.sampled_mask[-len(cue) :]))
                    self.assertEqual(
                        rendered.message_indices[-len(cue) :], [-1] * len(cue)
                    )
                    if rendered.is_content:
                        self.assertEqual(len(rendered.is_content), len(prompt))
                        self.assertFalse(any(rendered.is_content[-len(cue) :]))

        completion = hf.encode("12345", add_special_tokens=False)
        turn = SimpleNamespace(
            prompt_prefix_len=0,
            prompt_delta_token_ids=np.array(prompt),
            num_prompt_tokens=len(prompt),
            prompt_delta_image_placeholders=[],
            prompt_delta_images=[],
            completion_token_ids=np.array(completion),
            completion_logprobs=np.full(len(completion), -1.0),
            completion_topk_token_ids=None,
            min_policy_version=0,
            max_policy_version=0,
        )
        attempt = SimpleNamespace(advantage=0.0, group_id=0, rollout_id=0, turns=[turn])
        builder = TrainingSampleBuilder.Config().build()
        (sample,) = builder.rollout_to_training_samples(attempt)
        self.assertEqual(sample.token_ids.tolist(), prompt + completion)
        self.assertEqual(
            sample.loss_mask.tolist(), [False] * len(prompt) + [True] * len(completion)
        )

    def test_dataset_cursor_round_trip(self):
        config = PuzzleDataset.Config(task="vault", split="train", seed=123)
        dataset = config.build()
        next(dataset)
        state = dataset.state_dict()
        expected = next(dataset)
        restored = config.build()
        restored.load_state_dict(state)
        self.assertEqual(next(restored), expected)

    def test_recorder_filter_retains_unscored_rollouts(self):
        empty = SimpleNamespace(reward=None)
        solved = SimpleNamespace(reward=1.0)
        filt = AllRolloutsFilter.Config().build()
        self.assertEqual(
            filt([SimpleNamespace(rollouts=[empty, solved])]), [empty, solved]
        )

    def test_recipe_config_for_both_modes(self):
        toggles = {
            "LAB_STEPS": "2",
            "LAB_SEED": "123",
            "LAB_EVAL_EVERY": "1",
            "LAB_EVAL_N": "2",
            "LAB_TASK": "monster",
            "LAB_SPLIT": "test",
        }
        with patch.dict("os.environ", {**toggles, "LAB_EXPORT": "1"}, clear=True):
            baseline, distilled = grpo(), opd()
        self.assertIsNone(baseline.trainer.teacher)
        self.assertIsNone(baseline.trainer.loss.loss_fn.distillation)
        self.assertEqual(
            distilled.trainer.loss.loss_fn.distillation.reward_advantage_coef, 0.0
        )
        self.assertEqual(distilled.trainer.loss.loss_fn.distillation.kl_coef, 1.0)
        for config in (baseline, distilled):
            self.assertIsNone(config.model_state_dict_transport)
            self.assertIsNone(
                config.async_loop.training_batch_builder.rdma_min_tensor_bytes
            )
            self.assertFalse(
                config.async_loop.training_batch_builder.training_sample_builder.drop_zero_std_reward_groups
            )
            self.assertEqual(config.rollouter.validation_dataset.seed, 42)
            self.assertEqual(config.trainer.checkpointer.interval, 3)
            self.assertTrue(config.trainer.checkpointer.last_save_in_hf)
            self.assertFalse(config.trainer.checkpointer.load_only)
        with patch.dict("os.environ", {**toggles, "LAB_EXPORT": "0"}, clear=True):
            self.assertTrue(grpo().trainer.checkpointer.load_only)


class VersionBoundEvaluationTests(unittest.IsolatedAsyncioTestCase):
    async def test_periodic_eval_blocks_pull_task_completion(self):
        controller = object.__new__(LabController)
        controller.config = SimpleNamespace(
            eval_every=20, async_loop=SimpleNamespace(num_training_steps=40)
        )
        validation_started = asyncio.Event()
        finish_validation = asyncio.Event()

        async def evaluate(version):
            self.assertEqual(version, 20)
            validation_started.set()
            await finish_validation.wait()

        controller._evaluate_version = evaluate
        queue = asyncio.Queue()
        with patch.object(
            Controller,
            "_pull_model_state_dict_and_release_groups",
            new_callable=AsyncMock,
            return_value=0.125,
        ):
            task = asyncio.create_task(
                controller._pull_model_state_dict_and_release_groups(
                    20, training_batch_queue=queue
                )
            )
            await asyncio.wait_for(validation_started.wait(), timeout=2)
            self.assertFalse(task.done())
            finish_validation.set()
            self.assertEqual(await asyncio.wait_for(task, timeout=2), 0.125)
            self.assertEqual(
                await controller._pull_model_state_dict_and_release_groups(
                    40, training_batch_queue=queue
                ),
                0.125,
            )
        self.assertTrue(queue.empty())

    async def test_mixed_version_does_not_write_a_validation_row(self):
        controller = object.__new__(LabController)
        sample = make_puzzle("vault", "test", 0, 42)
        turn = SimpleNamespace(
            min_policy_version=19,
            max_policy_version=20,
            completion_message={"content": ""},
        )
        rollout = SimpleNamespace(reward=0, turns=[turn], status="completed")
        group = SimpleNamespace(rollouts=[rollout])
        with TemporaryDirectory() as directory:
            controller.config = SimpleNamespace(dump_folder=directory)
            controller._started_at = 0
            with patch.object(
                Controller,
                "_collect_validation_rollouts",
                new_callable=AsyncMock,
                return_value=([group], []),
            ):
                with self.assertRaisesRegex(RuntimeError, "exact policy version"):
                    await controller._collect_validation_rollouts(
                        samples=[sample],
                        sampling=None,
                        num_samples_per_prompt=1,
                        step=20,
                    )
                path = Path(directory) / "validation.jsonl"
                self.assertFalse(path.exists())
                turn.min_policy_version = 20
                await controller._collect_validation_rollouts(
                    samples=[sample], sampling=None, num_samples_per_prompt=1, step=20
                )
            result = json.loads(path.read_text())
            self.assertEqual(result["policy_version"], 20)
            self.assertEqual(result["puzzles"], 1)
            self.assertEqual(result["samples"][0]["puzzle_id"], sample["id"])
            self.assertGreater(result["elapsed_s"], 0)
