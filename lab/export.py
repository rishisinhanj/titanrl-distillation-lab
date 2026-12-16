"""Validate a lab export, including the pinned writer's tied output-head case."""

import json
from pathlib import Path


def finalize_export(folder):
    """Materialize an empty lm_head placeholder only when embeddings are tied."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    index = folder / "model.safetensors.index.json"
    metadata = json.loads(index.read_text())
    mapping = metadata["weight_map"]
    head, embed = "lm_head.weight", "model.embed_tokens.weight"
    if head in mapping and config.get("tie_word_embeddings") is True:
        shard = folder / mapping[head]
        if (
            shard.stat().st_size < 256
            and list(mapping.values()).count(mapping[head]) == 1
        ):
            # TorchTitan omits tied head weights. This DCP writer still creates
            # a 78-byte placeholder because the original HF index listed it.
            raw = shard.read_bytes()
            if int.from_bytes(raw[:8], "little") == len(raw) - 8 and json.loads(
                raw[8:]
            ) == {head: {"shape": [], "dtype": "", "data_offsets": [0, 0]}}:
                with safe_open(
                    folder / mapping[embed], framework="pt", device="cpu"
                ) as f:
                    weights = f.get_tensor(embed)
                    if tuple(weights.shape) != (
                        config["vocab_size"],
                        config["hidden_size"],
                    ):
                        raise ValueError(
                            "Unexpected embedding shape in tied checkpoint"
                        )
                    temp = shard.with_suffix(".pending")
                    save_file({head: weights}, temp, metadata={"format": "pt"})
                    temp.replace(shard)
                    metadata["metadata"]["total_size"] += (
                        weights.numel() * weights.element_size()
                    )
                    index.write_text(json.dumps(metadata, indent=2) + "\n")
    for filename in set(mapping.values()):
        with safe_open(folder / filename, framework="pt", device="cpu") as f:
            if set(f.keys()) != {
                key for key, value in mapping.items() if value == filename
            }:
                raise ValueError(f"Incomplete checkpoint shard {filename}")
