"""Apply the AMD attention selection to a dedicated, pinned TorchTitan checkout."""

import sys
from pathlib import Path


def patch(root):
    registry = Path(root) / "torchtitan/rl/generator/vllm/registry.py"
    source = registry.read_text()
    target = "    if isinstance(kernel_config, VarlenInnerAttention.Config):\n        return AttentionBackendEnum.CUSTOM"
    replacement = """    if isinstance(kernel_config, VarlenInnerAttention.Config):
        import torch

        if torch.version.hip is not None:
            return AttentionBackendEnum.ROCM_ATTN
        return AttentionBackendEnum.CUSTOM"""
    if replacement in source:
        return
    if source.count(target) != 1:
        raise RuntimeError(
            "Unexpected source. Check out the lab's pinned TorchTitan revision."
        )
    registry.write_text(source.replace(target, replacement))


if __name__ == "__main__":
    patch(sys.argv[1])
