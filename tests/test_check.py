import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from lab.check import _check_file, source_digest
from tools.download_models import verify_files


class SnapshotTests(unittest.TestCase):
    def test_unusable_snapshots_fail_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                verify_files(root)
            for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
                (root / name).write_text("{}")
            index = root / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {}}))
            with self.assertRaisesRegex(ValueError, "no weight shards"):
                verify_files(root)
            index.write_text(json.dumps({"weight_map": {"x": "x.safetensors"}}))
            shard = root / "x.safetensors"
            shard.touch()
            with self.assertRaises(FileNotFoundError):
                verify_files(root)
            shard.write_bytes(b"x")
            verify_files(root)
            expected = hashlib.sha256(b"x").hexdigest()
            _check_file((shard, expected))
            shard.write_bytes(b"y")
            with self.assertRaisesRegex(ValueError, "differs"):
                _check_file((shard, expected))

    def test_source_fingerprint_is_repeatable(self):
        self.assertEqual(len(source_digest()), 64)
        self.assertEqual(source_digest(), source_digest())
