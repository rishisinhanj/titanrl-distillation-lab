"""Check the saved visual replay without loading models or launching training."""

import base64
import io
import json
import runpy
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from lab.tasks import make_puzzle
from results.report import audit, load_pairs

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "results" / "prism-cue-300"


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.book = json.loads((EXAMPLE / "example.ipynb").read_text(encoding="utf-8"))

    def test_saved_visuals_include_the_readme_board_and_chart_without_html(self):
        outputs = [o for cell in self.book["cells"] for o in cell.get("outputs", [])]
        self.assertEqual(len(outputs), 3)
        images = []
        for output in outputs:
            self.assertEqual(output["output_type"], "display_data")
            self.assertNotIn("text/html", output["data"])
            self.assertTrue(output["metadata"]["image/png"]["alt"])
            png = base64.b64decode(output["data"]["image/png"], validate=True)
            self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
            images.append(png)
        self.assertEqual(images[0], (ROOT / "docs" / "prism-lock.png").read_bytes())
        self.assertEqual(images[-1], (EXAMPLE / "early-learning.png").read_bytes())

    def test_headline_matches_all_benchmark_pairs(self):
        pairs = load_pairs(EXAMPLE)
        headline = "".join(self.book["cells"][0]["source"])
        self.assertEqual([p["seed"] for p in pairs], [42, 43, 44])
        for pair in pairs:
            audit(pair)
        for arm, label, milestone in (
            ("opd", "distillation", 60),
            ("grpo", "GRPO", 80),
        ):
            runs = [p["arms"][arm] for p in pairs]
            steps = [r["milestones"]["25%"]["confirmed_step"] for r in runs]
            self.assertEqual(steps, [milestone] * 3)
            solves = [
                row["solved"] / row["puzzles"]
                for run in runs
                for row in run["validation"]
                if row["step"] == 60
            ]
            self.assertIn(f"{label} solved {mean(solves):.1%}", headline)

    @unittest.skipUnless(
        find_spec("IPython") and find_spec("matplotlib"),
        "Rendering requires IPython and Matplotlib",
    )
    def test_guess_feedback_matches_the_opening_puzzle(self):
        with patch("IPython.display.display"):
            board = runpy.run_path(str(EXAMPLE / "replay.py"))["board"]

        pin = make_puzzle("prism", "play", 0, 42)["answer"]
        for guess, message in (
            (pin, "Unlocked!"),
            (str((int(pin[0]) + 1) % 10) + pin[1:], "4/5 correct"),
            (" ".join(pin), "without spaces"),
        ):
            with self.subTest(guess=guess), redirect_stdout(io.StringIO()) as out:
                board(guess)
                self.assertIn(message, out.getvalue())
