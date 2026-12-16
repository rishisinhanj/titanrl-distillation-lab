"""Fail before launching workers if a workshop dependency is missing."""

import json
import os
import shutil
import sys
from pathlib import Path


def inspect():
    import torch
    import torchstore  # noqa: F401
    import vllm
    from torchtitan.rl.generator.vllm import registry
    from transformers import AutoTokenizer

    from lab.recipe import grpo, opd

    if not torch.version.hip or torch.cuda.device_count() < 8:
        raise RuntimeError("Expose all eight AMD GPUs to the prepared ROCm container.")
    names = [torch.cuda.get_device_name(i) for i in range(8)]
    if any("MI355X" not in name for name in names):
        raise RuntimeError(f"This lab targets an 8 x MI355X node. Detected {names}")
    if (
        "return AttentionBackendEnum.ROCM_ATTN"
        not in Path(registry.__file__).read_text()
    ):
        raise RuntimeError(
            "The ROCm attention overlay is missing. Rebuild the lab image."
        )
    root = Path(os.environ["LAB_MODELS"])
    checkpoints = [root / name for name in ("Qwen3-1.7B", "Qwen3-8B")]
    for checkpoint in checkpoints:
        index = checkpoint / "model.safetensors.index.json"
        if not index.is_file():
            raise FileNotFoundError(
                f"Missing {index}. Run tools/start_lab.sh download-models."
            )
        shards = set(json.loads(index.read_text())["weight_map"].values())
        for part in shards:
            if (
                not (checkpoint / part).is_file()
                or not (checkpoint / part).stat().st_size
            ):
                raise FileNotFoundError(f"Missing model shard {checkpoint / part}")
    a, b = [
        AutoTokenizer.from_pretrained(p, local_files_only=True) for p in checkpoints
    ]
    if a.get_vocab() != b.get_vocab():
        raise ValueError("Teacher and student token-to-ID mappings differ.")
    if shutil.disk_usage("/dev/shm").total < 16 * 1024**3:
        raise RuntimeError(
            "Insufficient shared memory. Use the lab container launcher."
        )
    if shutil.disk_usage(os.environ["LAB_RUNS"]).free < 12 * 1024**3:
        raise RuntimeError(
            "Leave at least 12 GiB free for the two student exports and logs."
        )
    grpo()
    opd()
    return {
        "gpu": names[0],
        "visible": len(names),
        "hip": torch.version.hip,
        "torch": str(torch.__version__),
        "vllm": vllm.__version__,
        "python": sys.version.split()[0],
    }


if __name__ == "__main__":
    result = inspect()
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2))
