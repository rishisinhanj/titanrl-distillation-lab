"""TitanRL adapters for the notebook's deterministic puzzle tasks."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

from renderers import Qwen3RendererConfig
from renderers.qwen3 import Qwen3Renderer
from torchtitan.components.renderer import RendererConfig, RendererTokenizerWrapper
from torchtitan.observability.metrics import BaseLogger
from torchtitan.rl.rollout.data import RLDataset
from torchtitan.rl.rollout.message_env import (
    MessageEnv,
    MessageEnvInitOutput,
    MessageEnvStepOutput,
)
from torchtitan.rl.rollout.recorder import KeepExtremeRewardsFilter
from torchtitan.rl.rollout.rubric import RewardFn

from lab.tasks import PRISM_PREFILL, make_puzzle, score


class PrismRenderer(Qwen3Renderer):
    """Prime a one-turn PIN response. The cue is unsampled prompt context."""

    def render(self, messages, *, tools=None, add_generation_prompt=False):
        rendered = super().render(
            messages, tools=tools, add_generation_prompt=add_generation_prompt
        )
        if add_generation_prompt:
            cue = self._encode(PRISM_PREFILL)
            rendered.token_ids.extend(cue)
            rendered.message_indices.extend([-1] * len(cue))
            rendered.sampled_mask.extend([False] * len(cue))
            if rendered.is_content:
                rendered.is_content.extend([False] * len(cue))
        return rendered


@dataclass(kw_only=True, slots=True)
class PrismRendererConfig(RendererConfig):
    def build(self, *, tokenizer, vision_processor=None):
        return PrismRenderer(
            RendererTokenizerWrapper(tokenizer),
            Qwen3RendererConfig(enable_thinking=False),
        )


class PuzzleDataset(RLDataset):
    @dataclass(kw_only=True, slots=True)
    class Config(RLDataset.Config):
        task: str
        split: str
        seed: int
        size: int | None = None

    def __init__(self, config: Config):
        self.config = config
        self.index = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.config.size is not None and self.index >= self.config.size:
            raise StopIteration
        sample = make_puzzle(
            self.config.task, self.config.split, self.index, self.config.seed
        )
        self.index += 1
        return sample

    def state_dict(self):
        return {"index": self.index}

    def load_state_dict(self, state_dict):
        index = state_dict["index"]
        if type(index) is not int or index < 0:
            raise ValueError("Invalid puzzle dataset cursor")
        self.index = index


class PuzzleEnv(MessageEnv):
    @dataclass(kw_only=True, slots=True)
    class Config(MessageEnv.Config):
        pass

    def __init__(self, config: Config, *, env_input: dict):
        self.puzzle = env_input

    async def init(self):
        return MessageEnvInitOutput(
            init_prompt_messages=[{"role": "user", "content": self.puzzle["prompt"]}]
        )

    async def step(self, completion_message):
        return MessageEnvStepOutput(done=True)


def completion_text(rollout):
    if not rollout.turns:
        return ""
    message = rollout.turns[-1].completion_message or {}
    content = message.get("content")
    return content if isinstance(content, str) else ""


class PuzzleSolved(RewardFn):
    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        pass

    async def __call__(self, rollout, env_input):
        return float(score(env_input, completion_text(rollout))["solved"])


class PuzzleProgress(RewardFn):
    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        pass

    async def __call__(self, rollout, env_input):
        return float(score(env_input, completion_text(rollout))["progress"])


class AllRolloutsFilter(KeepExtremeRewardsFilter):
    """Retain every rollout the framework delivers, including unscored entries."""

    @dataclass(kw_only=True, slots=True)
    class Config(KeepExtremeRewardsFilter.Config):
        pass

    def __call__(self, groups):
        return [rollout for group in groups for rollout in group.rollouts]


class JsonlMetricLogger(BaseLogger):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseLogger.Config):
        pass

    def __init__(self, config: Config, *, log_dir, config_dict=None, tag=None):
        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "metrics.jsonl"

    def log(self, metrics, step):
        finite = {
            name: value for name, value in metrics.items() if math.isfinite(value)
        }
        row = {"step": step, "metrics": finite}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
