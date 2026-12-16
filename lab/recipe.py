"""Standalone TitanRL recipes for the GRPO and pure-OPD workshop arms."""

import math
import os
from pathlib import Path

from renderers import Qwen3RendererConfig
from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.components.renderer import from_renderers
from torchtitan.config import DebugConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.qwen3 import build_model_config
from torchtitan.rl.controller.controller import AsyncLoopConfig, ValidationConfig
from torchtitan.rl.generator.generator import Generator
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.types import SamplingConfig
from torchtitan.rl.generator.vllm.config import VLLMCudaGraphConfig
from torchtitan.rl.generator.vllm.engine import VLLMEngine
from torchtitan.rl.observability.metrics import MetricsProcessor
from torchtitan.rl.rollout.data import IterableRolloutDataLoader
from torchtitan.rl.rollout.recorder import RolloutSampleRecorder
from torchtitan.rl.rollout.rollouter import MessageEnvRolloutWorker, Rollouter
from torchtitan.rl.rollout.rubric import Rubric
from torchtitan.rl.rollout.token_env import TokenEnv
from torchtitan.rl.trainer.losses import GRPOLoss, OnPolicyDistillation
from torchtitan.rl.trainer.teacher import Teacher
from torchtitan.rl.trainer.trainer import Trainer
from torchtitan.rl.trainer.training_batch_builder import TrainingBatchBuilder
from torchtitan.rl.trainer.training_sample_builder import TrainingSampleBuilder
from torchtitan_recipes.rl.model_configs import build_rl_model_configs

from lab.controller import LabController
from lab.tasks import TASKS, evaluation_seed
from lab.titan import (
    AllRolloutsFilter,
    JsonlMetricLogger,
    PrismRendererConfig,
    PuzzleDataset,
    PuzzleEnv,
    PuzzleProgress,
    PuzzleSolved,
)


def _integer(name, default, *, minimum=1):
    value = int(os.getenv(name, str(default)))
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _config(*, use_teacher):
    task = os.getenv("LAB_TASK", "prism")
    split = os.getenv("LAB_SPLIT", "test")
    if task not in TASKS:
        raise ValueError(f"LAB_TASK must be one of {TASKS}")
    if split not in ("dev", "test"):
        raise ValueError("LAB_SPLIT must be dev or test")

    steps = _integer("LAB_STEPS", 60)
    seed = _integer("LAB_SEED", 42, minimum=0)
    eval_every = _integer("LAB_EVAL_EVERY", 20)
    eval_n = _integer("LAB_EVAL_N", 32)
    prompts = _integer("LAB_PROMPTS", 4)
    samples = _integer("LAB_SAMPLES", 8, minimum=2)
    max_tokens = _integer("LAB_MAX_TOKENS", 64)
    seq_len = max(2048, 256 * math.ceil((1024 + max_tokens) / 256))
    export_setting = os.getenv("LAB_EXPORT", "1")
    if export_setting not in ("0", "1"):
        raise ValueError("LAB_EXPORT must be 0 or 1")
    export = export_setting == "1"
    filtered = os.getenv("LAB_FILTER_ZERO", "0")
    if filtered not in ("0", "1") or (use_teacher and filtered == "1"):
        raise ValueError("LAB_FILTER_ZERO=1 applies only to reward-only GRPO")
    learning_rate = float(os.getenv("LAB_LR", "2e-6"))
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("LAB_LR must be finite and positive")

    assets = Path(os.getenv("LAB_MODELS", "./models")).expanduser().resolve()
    trainer_parallelism = ParallelismConfig(
        data_parallel_shard_degree=1, tensor_parallel_degree=2
    )
    generator_parallelism = InferenceParallelismConfig(
        data_parallel_degree=1, tensor_parallel_degree=4
    )

    def build(flavor):
        return build_rl_model_configs(
            build_model_config,
            flavor,
            seq_len=seq_len,
            attn_backend="varlen",
            trainer_parallelism=trainer_parallelism,
            generator_parallelism=generator_parallelism,
        )

    student_model, generator_model = build("1.7B")
    teacher = None
    distillation = None
    if use_teacher:
        teacher_model, _ = build("8B")
        teacher = Teacher.Config(
            model=teacher_model, hf_assets_path=str(assets / "Qwen3-8B")
        )
        distillation = OnPolicyDistillation.Config(
            kl_coef=1.0, reward_advantage_coef=0.0
        )

    return LabController.Config(
        eval_every=eval_every,
        hf_assets_path=str(assets / "Qwen3-1.7B"),
        # TorchStore carries weights; the batch builder sends ordinary tensors.
        model_state_dict_transport=None,
        async_loop=AsyncLoopConfig(
            num_training_steps=steps,
            num_prompts_per_train_step=prompts,
            num_samples_per_prompt=samples,
            validation=ValidationConfig(
                steps=eval_n,
                temperature=0.0,
                num_samples_per_prompt=1,
                freq=None,
                validate_at_step_0=False,
                validate_after_training=True,
            ),
            training_batch_builder=TrainingBatchBuilder.Config(
                rdma_min_tensor_bytes=None,
                training_sample_builder=TrainingSampleBuilder.Config(
                    drop_zero_std_reward_groups=filtered == "1",
                ),
            ),
        ),
        rollouter=Rollouter.Config(
            training_dataloader=IterableRolloutDataLoader.Config(
                dataset=PuzzleDataset.Config(task=task, split="train", seed=seed)
            ),
            validation_dataset=PuzzleDataset.Config(
                task=task,
                split=split,
                seed=evaluation_seed(task, split, seed),
                size=eval_n,
            ),
            rollouts_per_worker=max(128, samples),
            worker=MessageEnvRolloutWorker.Config(
                message_env=PuzzleEnv.Config(),
                token_env=TokenEnv.Config(max_rollout_tokens=seq_len),
                rubric=Rubric.Config(
                    reward_fns=[
                        PuzzleSolved.Config(weight=1.0),
                        PuzzleProgress.Config(weight=0.5),
                    ],
                ),
            ),
        ),
        renderer=PrismRendererConfig()
        if task == "prism"
        else from_renderers(Qwen3RendererConfig(enable_thinking=False)),
        metrics=MetricsProcessor.Config(loggers=[JsonlMetricLogger.Config()]),
        rollout_recorder=RolloutSampleRecorder.Config(
            filter=AllRolloutsFilter.Config(), log_tensors=True, log_logprobs=True
        ),
        trainer=Trainer.Config(
            model=student_model,
            teacher=teacher,
            debug=DebugConfig(seed=seed),
            optim=Optim.Config(
                optimizer=OptimizersContainer.Config(
                    optimizers=[AdamW.Config(pattern=r".*", lr=learning_rate)]
                ),
                lr_scheduler=LRSchedulersContainer.Config(
                    warmup_steps=min(2, steps - 1), decay_type="linear"
                ),
            ),
            training=TrainingConfig(
                steps=steps,
                disable_accelerator_graphs=True,
                preprocess_microbatch_groups_lazily=True,
                num_tokens_per_microbatch_per_dp_rank=2 * seq_len,
            ),
            parallelism=trainer_parallelism,
            checkpointer=CheckpointManager.Config(
                initial_load_in_hf=True,
                interval=steps + 1,
                load_only=not export,
                last_save_model_only=True,
                last_save_in_hf=export,
                export_dtype="bfloat16",
            ),
            loss=ChunkedLossWrapper.Config(
                num_chunks=8,
                loss_fn=GRPOLoss.Config(
                    global_vocab_size=decoder_vocab_size(student_model),
                    distillation=distillation,
                ),
            ),
        ),
        generator=Generator.Config(
            model=generator_model,
            parallelism=generator_parallelism,
            checkpointer=None,
            debug=DebugConfig(seed=seed),
            engine=VLLMEngine.Config(cuda_graph=VLLMCudaGraphConfig(mode="NONE")),
            model_state_dict_load_mode="cpu_prefetch",
            sampling=SamplingConfig(temperature=1.0, max_tokens=max_tokens),
        ),
    )


def grpo():
    """Reward-only baseline with the same zero-variance group handling as OPD."""
    return _config(use_teacher=False)


def opd():
    """Pure on-policy distillation from a frozen Qwen3-8B teacher."""
    return _config(use_teacher=True)
