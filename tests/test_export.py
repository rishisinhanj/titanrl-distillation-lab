"""Regression fixture for the empty second shard observed on MI355X."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from lab.export import finalize_export


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
    "Needs PyTorch and safetensors",
)
class ExportTests(unittest.TestCase):
    def setUp(self):
        import torch
        from safetensors.torch import save_file

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.config = self.folder / "config.json"
        self.config.write_text(
            json.dumps({"vocab_size": 4, "hidden_size": 3, "tie_word_embeddings": True})
        )
        self.index = self.folder / "model.safetensors.index.json"
        self.index.write_text(
            json.dumps(
                {
                    "weight_map": {
                        "lm_head.weight": "two.safetensors",
                        "model.embed_tokens.weight": "one.safetensors",
                    },
                    "metadata": {"total_size": 24},
                }
            )
        )
        self.weights = torch.arange(12, dtype=torch.bfloat16).view(4, 3)
        save_file(
            {"model.embed_tokens.weight": self.weights}, self.folder / "one.safetensors"
        )
        self.head = self.folder / "two.safetensors"
        header = json.dumps(
            {"lm_head.weight": {"shape": [], "dtype": "", "data_offsets": [0, 0]}}
        ).encode()
        self.head.write_bytes(len(header).to_bytes(8, "little") + header)

    def test_repairs_only_the_tied_shard_and_is_idempotent(self):
        from safetensors.torch import load_file

        finalize_export(self.folder)
        finalize_export(self.folder)
        self.assertTrue(load_file(self.head)["lm_head.weight"].equal(self.weights))
        self.assertEqual(
            json.loads(self.index.read_text())["metadata"]["total_size"], 48
        )

    def test_never_infers_untied_weights(self):
        from safetensors import SafetensorError

        self.config.write_text('{"tie_word_embeddings":false}')
        with self.assertRaises(SafetensorError):
            finalize_export(self.folder)
