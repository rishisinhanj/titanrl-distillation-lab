import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from lab.runner import (
    confirmed_crossing,
    milestone_lines,
    recorded_rollouts,
    run_process,
    validate_run,
)
from lab.tasks import make_puzzle


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = {
            "LAB_TASK": "keypad",
            "LAB_SPLIT": "test",
            "LAB_SEED": 43,
            "LAB_EVAL_N": 2,
            "LAB_STEPS": 3,
            "LAB_EVAL_EVERY": 2,
        }
        self.rows = []
        for step in (0, 2, 3):
            samples = []
            for i in range(2):
                puzzle = make_puzzle("keypad", "test", i, 42)
                samples.append(
                    {
                        "puzzle": puzzle,
                        "puzzle_id": puzzle["id"],
                        "response": puzzle["answer"],
                        "solved": 1,
                        "min_policy_version": step,
                        "max_policy_version": step,
                    }
                )
            self.rows.append(
                {
                    "step": step,
                    "policy_version": step,
                    "elapsed_s": 2 + step,
                    "solved": 2,
                    "puzzles": 2,
                    "solve_rate": 1,
                    "samples": samples,
                }
            )

    def validate(self):
        (self.root / "validation.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in self.rows)
        )
        return validate_run(self.root, self.config)

    def test_accepts_final_partial_interval_and_common_test_seed(self):
        self.assertEqual(self.validate(), self.rows)

    def test_unexpected_evaluation_seed_fails_before_grading(self):
        self.config["evaluation_seed"] = 43
        with self.assertRaisesRegex(ValueError, "Evaluation seed"):
            self.validate()

    def test_mixed_policy_must_fail(self):
        self.rows[1]["samples"][0]["min_policy_version"] = 1
        with self.assertRaisesRegex(ValueError, "Mixed policy"):
            self.validate()

    def test_regraded(self):
        self.rows[1]["samples"][0]["response"] = "wrong"
        with self.assertRaisesRegex(ValueError, "scorer"):
            self.validate()

    def test_repeated_puzzle_rejected(self):
        self.rows[1]["samples"][0] = self.rows[1]["samples"][1]
        with self.assertRaisesRegex(ValueError, "Unexpected held-out"):
            self.validate()

    def test_missing_intermediate_rejected(self):
        del self.rows[1]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.validate()

    def test_interrupted_threshold_streak(self):
        rows = [
            {"step": i, "solve_rate": x}
            for i, x in enumerate((0.2, 0.35, 0.18, 0.25, 0.27))
        ]
        self.assertIsNone(confirmed_crossing(rows[:4], 0.25))
        self.assertEqual(confirmed_crossing(rows, 0.25)["step"], 4)

    def test_recorded_tokens_exclude_validation_and_count_all_logged_attempts(self):
        path = self.root / "rollout_samples.jsonl"
        attempts = [
            {"is_validation": validate, "turns": [{"completion_token_ids": ids}]}
            for validate, ids in ((True, [1]), (False, [2, 3]), (False, [4, 5, 6]))
        ]
        path.write_text("".join(json.dumps(row) + "\n" for row in attempts))
        self.assertEqual(
            recorded_rollouts(path),
            {"recorded_attempts": 2, "recorded_output_tokens": 5},
        )

    def test_milestone_labels_require_two_comparable_times(self):
        def series(start, last, seconds):
            return [
                {"step": i * 20, "solve_rate": n, "elapsed_s": seconds + i}
                for i, n in enumerate((start, 0.35, last))
            ]

        rows = {"grpo": series(0.05, 0.4, 200), "opd": series(0.1, 0.5, 150)}
        self.assertIn("50 seconds earlier", " ".join(milestone_lines(rows, 0.25)))
        rows["grpo"] = series(0.05, 0.1, 200)
        text = " ".join(milestone_lines(rows, 0.25))
        self.assertIn("unconfirmed", text)
        self.assertNotIn("earlier", text)
        rows["grpo"] = series(0.3, 0.4, 200)
        text = " ".join(milestone_lines(rows, 0.25))
        self.assertIn("already at target", text)
        self.assertNotIn("earlier", text)

    def test_retry_preserves_logs(self):
        path = self.root / "test.log"
        path.write_text("old")
        run_process(["this"], path)
        self.assertEqual(path.read_text(), "old")
        self.assertEqual(len(list(self.root.glob("test*.log"))), 2)
