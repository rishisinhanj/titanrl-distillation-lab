import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lab.benchmark import milestones, run_pair


class BenchmarkTests(unittest.TestCase):
    def test_both_confirmations_recorded(self):
        rows = [
            {"step": i * 20, "elapsed_s": i + 0.1236, "solve_rate": x}
            for i, x in enumerate([0.25, 0.30, 0.51, 0.48, 0.50, 0.51])
        ]
        results = milestones(rows)
        self.assertTrue(results["25%"]["met_at_start"])
        self.assertEqual(results["25%"]["confirmed_step"], 20)
        self.assertFalse(results["50%"]["met_at_start"])
        self.assertEqual(results["50%"]["confirmed_step"], 100)
        self.assertEqual(results["50%"]["confirmed_s"], 5.124)
        self.assertIsNone(milestones(rows[:-1])["50%"]["confirmed_step"])

    def test_failure_preserves_an_attempt_without_reporting_a_miss(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch("lab.benchmark.run_arm", side_effect=TimeoutError),
                self.assertRaises(TimeoutError),
            ):
                run_pair(root, "keypad", 43, ("opd", "grpo"), {})
            record = json.loads((root / "keypad-43/pair.json").read_text())
            self.assertEqual(record["arms"]["opd"]["status"], "timeout")
            self.assertEqual(record["arms"]["grpo"]["status"], "not_started")
            self.assertNotIn("milestones", record["arms"]["opd"])
