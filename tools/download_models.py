#!/usr/bin/env python3
"""Pre-stage the exact public Hugging Face snapshots used by the lab."""

import argparse
import json
import os
from pathlib import Path

MODELS = {
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
}
MARKER = ".lab-source"
PATTERNS = ("*.json", "*.safetensors", "merges.txt", "LICENSE")


def verify_files(snapshot):
    for filename in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        if not (snapshot / filename).is_file():
            raise FileNotFoundError(snapshot / filename)
    index = snapshot / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    if not shards:
        raise ValueError(f"{index} has no weight shards.")
    for shard in shards:
        path = snapshot / shard
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)


def stage_models(root):
    from huggingface_hub import snapshot_download

    root.mkdir(parents=True, exist_ok=True)
    for repository, revision in MODELS.items():
        destination = root / repository.rsplit("/", 1)[1]
        marker = destination / MARKER
        identity = f"{repository}@{revision}"
        if destination.exists():
            if (
                not marker.is_file()
                or marker.read_text(encoding="utf-8").strip() != identity
            ):
                raise ValueError(
                    f"{destination} does not have the expected snapshot marker. "
                    "Use a separate models directory for the pinned download."
                )
            verify_files(destination)
            print(f"Ready {identity} at {destination}", flush=True)
            continue

        # A retry can reuse any shards already downloaded for this revision.
        staging = root / f".{destination.name}-{revision}.partial"
        print(f"Downloading {identity} into {root}", flush=True)
        snapshot_download(
            repository,
            revision=revision,
            local_dir=staging,
            allow_patterns=PATTERNS,
            token=False,
        )
        verify_files(staging)
        (staging / MARKER).write_text(f"{identity}\n", encoding="utf-8")
        staging.rename(destination)
        print(f"Ready {identity} at {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models-dir", type=Path, default=Path(os.getenv("LAB_MODELS", "models"))
    )
    stage_models(parser.parse_args().models_dir.expanduser().resolve())
