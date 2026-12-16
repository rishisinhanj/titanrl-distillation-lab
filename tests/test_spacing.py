import io
import json
import unittest
from contextlib import redirect_stdout
from copy import deepcopy

from lab.spacing import ARCHIVE, archived_samples, check_spacing, inspect_spacing
from lab.tasks import make_puzzle, score


class SpacingTests(unittest.TestCase):
    def test_only_single_ascii_spaces_are_eligible_and_scores_do_not_change(self):
        puzzle = make_puzzle("prism", "play", 0, 42)
        pin = puzzle["answer"]
        spaced = " ".join(pin)
        replies = [
            pin,
            spaced,
            " " + spaced + "\n",
            "  ".join(pin),
            "\t".join(pin),
            "PIN " + spaced,
            " ".join(pin + "0"),
            " ".join(pin[:-1]),
            " ".join(str((int(digit) + 1) % 10) for digit in pin),
        ]
        samples = [{"puzzle": puzzle, "response": r} for r in replies]
        original = deepcopy(samples)
        checked = check_spacing(samples)
        self.assertEqual(samples, original)
        self.assertEqual(
            [c["diagnostic"] for c in checked], [1, 1, 1, 0, 0, 0, 0, 0, 0]
        )
        self.assertEqual([c["official"] for c in checked], [1, 0, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(score(puzzle, spaced)["progress"], 0)

    def test_saved_run_is_independently_regradable(self):
        data = json.loads(ARCHIVE.read_text())
        samples = archived_samples(data, 43, "opd", 100)
        results = check_spacing(samples)
        self.assertEqual(len(results), 128)
        self.assertEqual(sum(c["spaced"] for c in results), 128)
        self.assertEqual(sum(c["official"] for c in results), 0)
        self.assertEqual(sum(c["diagnostic"] for c in results), 88)
        self.assertEqual([results[i]["diagnostic"] for i in (0, 2)], [1, 0])

    def test_saved_and_live_are_labeled_separately(self):
        text = io.StringIO()
        with redirect_stdout(text):
            inspect_spacing()
        self.assertIn("Saved Quick benchmark", text.getvalue())
        self.assertNotIn("Your live run", text.getvalue())
        puzzle = make_puzzle("prism", "play", 0, 42)
        rows = [{"samples": [{"puzzle": puzzle, "response": puzzle["answer"]}]}]
        with redirect_stdout(text):
            inspect_spacing({"opd": rows, "grpo": rows}, attempt=3)
        self.assertIn("Your live run", text.getvalue())
        self.assertIn("0 spaced replies · 1/1 official", text.getvalue())

    def test_optional_exercise_allows_one_completed_arm(self):
        puzzle = make_puzzle("prism", "play", 2, 42)
        rows = [{"samples": [{"puzzle": puzzle, "response": puzzle["answer"]}]}]
        text = io.StringIO()
        with redirect_stdout(text):
            inspect_spacing({"grpo": rows})
        live = text.getvalue().split("Your live run")[-1]
        self.assertIn("GRPO · 0 spaced replies", live)
        self.assertNotIn("Distillation", live)
