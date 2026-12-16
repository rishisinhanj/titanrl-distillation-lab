"""Fail before launching workers if a workshop dependency is missing."""

import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

from tools.download_models import MARKER, MODELS, verify_files

ROOT = Path(__file__).resolve().parents[1]


def _check_file(item):
    path, expected = item
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"File differs from the pinned checkpoint: {path}")


def verify_snapshots(root):
    """Also validate shared snapshots staged without the download helper."""
    manifest = json.loads((ROOT / "lab/model_hashes.json").read_text())
    files = []
    checkpoints = []
    for repository, revision in MODELS.items():
        checkpoint = root / repository.rsplit("/", 1)[1]
        verify_files(checkpoint)
        marker = checkpoint / MARKER
        if marker.exists() and marker.read_text().strip() != f"{repository}@{revision}":
            raise ValueError(f"Unexpected checkpoint revision at {checkpoint}")
        files.extend(
            (checkpoint / name, expected)
            for name, expected in manifest[checkpoint.name].items()
        )
        checkpoints.append(checkpoint)
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(_check_file, files))
    return checkpoints


def source_digest():
    """Fingerprint the actual mounted notebook, recipes and launcher."""
    digest = hashlib.sha256()
    for pattern in (
        "Distillation_Lab.ipynb",
        "results/prism-cue/answers.json",
        "results/prism-cue-300/workshop-1.json",
        "lab/*.py",
        "lab/*.json",
        "tools/*.py",
        "tools/*.sh",
    ):
        for path in sorted(ROOT.glob(pattern)):
            digest.update(str(path.relative_to(ROOT)).encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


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
    checkpoints = verify_snapshots(root)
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
        "lab_sha256": source_digest(),
        "checkpoints": MODELS,
        "packages": {
            key: version(key)
            for key in (
                "torchmonarch",
                "torchstore",
                "renderers",
                "transformers",
                "triton-rocm",
            )
        },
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
