"""Version-bound held-out evaluation for the live notebook comparison."""

import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from torchtitan.rl.controller.controller import Controller

from lab.export import finalize_export
from lab.tasks import score
from lab.titan import completion_text


class LabController(Controller):
    @dataclass(kw_only=True, slots=True)
    class Config(Controller.Config):
        eval_every: int = 20

    def __init__(self, config: Config):
        self._started_at = float(
            os.environ.get("LAB_LAUNCH_MONOTONIC", time.monotonic())
        )
        # Direct CLI launchers may provide an epoch timestamp instead.
        if "LAB_STARTED" in os.environ and "LAB_LAUNCH_MONOTONIC" not in os.environ:
            self._started_at -= time.time() - float(os.environ["LAB_STARTED"])
        output_dir = Path(config.dump_folder)
        artifacts = (
            "metrics.jsonl",
            "validation.jsonl",
            "rollout_samples.jsonl",
            "checkpoint",
        )
        collisions = [name for name in artifacts if (output_dir / name).exists()]
        if collisions:
            raise FileExistsError(
                f"Use a fresh LAB output directory. Existing artifacts in {output_dir}: "
                + ", ".join(collisions)
            )
        super().__init__(config)

    async def setup_async(self):
        await super().setup_async()
        await self._evaluate_version(self.start_step)

    async def _evaluate_version(self, version):
        started = time.monotonic()
        metrics = await self.validate(step=version)
        self.metrics_processor.log(step=version, metrics=metrics, is_validation=True)
        elapsed = time.monotonic() - started
        print(
            f"LAB_EVAL_COMPLETE version={version} elapsed_seconds={elapsed:.2f}",
            flush=True,
        )

    async def _pull_model_state_dict_and_release_groups(
        self, version, *, training_batch_queue
    ):
        pull_time = await super()._pull_model_state_dict_and_release_groups(
            version, training_batch_queue=training_batch_queue
        )
        # The trainer waits for this task before publishing the next policy.
        config = self.config
        if (
            version < config.async_loop.num_training_steps
            and version % config.eval_every == 0
        ):
            try:
                await self._evaluate_version(version)
            except Exception as error:
                if not training_batch_queue.full():
                    training_batch_queue.put_nowait(error)
                raise
        return pull_time

    async def _maybe_validate_after_training(self, *, step):
        if self._trainer_policy_version != step:
            raise RuntimeError(
                f"Training reached policy {self._trainer_policy_version}, expected {step}"
            )
        await self._evaluate_version(step)
        self._prepare_hf_export(step)

    def _prepare_hf_export(self, step):
        checkpointer = self.config.trainer.checkpointer
        if (
            checkpointer is None
            or checkpointer.load_only
            or not checkpointer.last_save_in_hf
        ):
            return
        export_dir = (
            Path(self.config.dump_folder)
            / checkpointer.folder
            / "exports"
            / f"step-{step}"
        )
        if not any(export_dir.glob("*.safetensors")):
            raise RuntimeError(f"Missing final Hugging Face weights in {export_dir}")
        assets = Path(self.config.hf_assets_path)
        # DCP writes the weights. Preserve the matching HF model and tokenizer metadata.
        for filename in (
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "special_tokens_map.json",
            "added_tokens.json",
            "chat_template.jinja",
        ):
            original = assets / filename
            if original.is_file():
                shutil.copy2(original, export_dir / filename)
        finalize_export(export_dir)
        print(f"LAB_HF_EXPORT path={export_dir.resolve()}", flush=True)

    async def _collect_validation_rollouts(
        self, *, samples, sampling, num_samples_per_prompt, step
    ):
        groups, metrics = await super()._collect_validation_rollouts(
            samples=samples,
            sampling=sampling,
            num_samples_per_prompt=num_samples_per_prompt,
            step=step,
        )
        if num_samples_per_prompt != 1 or len(groups) != len(samples):
            raise RuntimeError(
                f"Incomplete validation at policy {step}: "
                f"received {len(groups)} of {len(samples)} puzzle groups"
            )

        rows = []
        for puzzle, group in zip(samples, groups, strict=True):
            if len(group.rollouts) != 1:
                raise RuntimeError(
                    f"Incomplete validation for {puzzle['id']} at policy {step}"
                )
            rollout = group.rollouts[0]
            if (
                rollout.reward is None
                or not rollout.turns
                or any(
                    turn.min_policy_version != step or turn.max_policy_version != step
                    for turn in rollout.turns
                )
            ):
                raise RuntimeError(
                    f"Missing response, reward, or exact policy version for {puzzle['id']} "
                    f"at validation policy {step}: status={rollout.status}"
                )
            response = completion_text(rollout)
            outcome = score(puzzle, response)
            rows.append(
                {
                    "puzzle_id": puzzle["id"],
                    "puzzle": puzzle,
                    "response": response,
                    "status": str(rollout.status),
                    "solved": int(outcome["solved"]),
                    "progress": float(outcome["progress"]),
                    "valid": bool(outcome["valid"]),
                    "min_policy_version": step,
                    "max_policy_version": step,
                }
            )

        if not rows:
            raise RuntimeError(f"No held-out puzzles at validation policy {step}")
        solved = sum(row["solved"] for row in rows)
        payload = {
            "step": step,
            "policy_version": step,
            "elapsed_s": max(0.0, time.monotonic() - self._started_at),
            "puzzles": len(rows),
            "solved": solved,
            "solve_rate": solved / len(rows),
            "samples": rows,
        }
        path = Path(self.config.dump_folder) / "validation.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n"
            )
        return groups, metrics
