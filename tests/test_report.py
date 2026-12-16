import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from results.report import load_pairs, paired_delta


class ReportTests(unittest.TestCase):
    def test_milestones_require_both_observed_crossings_and_eligible_baselines(self):
        grpo = {"met_at_start": False, "confirmed_s": 90}
        opd = {"met_at_start": False, "confirmed_s": 80}
        pair = {
            "arms": {
                name: {"milestones": {"25%": record}}
                for name, record in (("grpo", grpo), ("opd", opd))
            }
        }
        self.assertEqual(paired_delta(pair, "25%"), 10)
        opd["met_at_start"] = True
        self.assertIsNone(paired_delta(pair, "25%"))
        opd["met_at_start"] = False
        grpo["confirmed_s"] = None
        self.assertIsNone(paired_delta(pair, "25%"))

    def test_read_real_and_compact_schemas(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            for seed in (42, 43, 44):
                entry = {
                    "seed": seed,
                    "task": "prism",
                    "lab_sha256": "abc",
                    "filter_control": False,
                    "arms": {"grpo": {"status": "complete"}},
                }
                folder = root / f"prism-{seed}"
                folder.mkdir()
                (folder / "pair.json").write_text(json.dumps(entry))
            self.assertEqual(len(load_pairs(root)), 3)
            for seed in (42, 43, 44):
                (root / f"prism-{seed}/pair.json").rename(root / f"seed-{seed}.json")
            self.assertEqual(len(load_pairs(root)), 3)
            entry["evaluation_seed"] = 299
            (root / "seed-44.json").write_text(json.dumps(entry))
            with self.assertRaisesRegex(ValueError, "Mixed test suites"):
                load_pairs(root)
            (root / "seed-44.json").unlink()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                load_pairs(root)
