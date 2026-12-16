"""Coverage for the pre-training questions and the learner's prediction."""

import io
import unittest
from contextlib import redirect_stdout
from types import ModuleType
from unittest.mock import Mock, patch

from lab.lesson import check_prediction, coach_html
from tools.build_notebook import make_notebook


class LessonTests(unittest.TestCase):
    def test_coaching_choices_use_the_recorded_tie_and_two_opposite_signals(self):
        html = coach_html()
        self.assertEqual(html.count("<details>"), 4)
        self.assertNotIn("<script", html)
        self.assertIn("all eight reward advantages are zero", html)
        self.assertIn("Student 42.8%", html)
        self.assertIn("Teacher 67.5%", html)
        self.assertIn("Teacher signal +0.45", html)
        self.assertIn("Teacher signal -10.00", html)

    def test_prediction_uses_step_60_even_when_final_winner_differs(self):
        for a, b, guess in (
            (89, 31, "GRPO"),
            (23, 45, "distillation"),
            (62, 62, "tie"),
        ):
            rows = {
                arm: [
                    {"step": step, "solved": value, "puzzles": 128}
                    for step, value in [(60, n), (100, 128 - n)]
                ]
                for arm, n in (("grpo", a), ("opd", b))
            }
            with self.subTest(guess=guess), redirect_stdout(io.StringIO()) as out:
                check_prediction(guess, rows)
                result = out.getvalue()
                self.assertIn("You called it!", result)
                self.assertIn("Your live runs", result)
                self.assertIn(f"Distillation solved {b}", result)
                self.assertIn(f"GRPO solved {a}", result)
                self.assertNotIn("Saved", result)

    def test_saved_comparison_is_labeled_and_never_fills_in_missing_live_data(self):
        with redirect_stdout(io.StringIO()) as out:
            check_prediction("grpo")
            self.assertIn("Saved Prism Lock workshop", out.getvalue())
            self.assertIn("Distillation solved 98", out.getvalue())
            self.assertIn("GRPO solved 62", out.getvalue())
            self.assertNotIn("You called it!", out.getvalue())
            with self.assertRaisesRegex(RuntimeError, "Complete both"):
                check_prediction("grpo", {"grpo": []})
            with self.assertRaisesRegex(RuntimeError, "No evaluation"):
                check_prediction("grpo", {"grpo": [], "opd": []})

    def test_live_path_runs_lesson_before_training_and_checks_own_result(self):
        calls = []
        module = ModuleType("lab.workshop")
        workshop = module.Workshop = Mock()
        trainer = workshop.return_value
        trainer.rows = {
            arm: [{"step": 60, "solved": n, "puzzles": 128}]
            for arm, n in (("opd", 34), ("grpo", 76))
        }
        trainer.explain_tokens.return_value = []
        with (
            patch.dict("sys.modules", {"lab.workshop": module}),
            patch("lab.visuals.display_round"),
            patch("lab.grpo_lesson.show_group") as practice,
            patch("lab.lesson.coach") as quiz,
            redirect_stdout(io.StringIO()) as out,
        ):
            namespace = {}
            for cell in make_notebook()["cells"]:
                if cell["cell_type"] != "code":
                    continue
                calls.append(cell["id"])
                exec("".join(cell["source"]), namespace)  # noqa: S102 - locally generated cells
                if cell["id"] == "prediction":
                    practice.assert_called_once_with([3, 0, 1, 1, 2, 2, 3, 0])
                    quiz.assert_called_once()
                    workshop.assert_not_called()
                    namespace["PREDICTION"] = "grpo"
                if cell["id"] == "comparison":
                    break
            self.assertLess(calls.index("prediction"), calls.index("gpu-setup"))
            trainer.preflight.assert_called_once()
            self.assertEqual(
                [c.args for c in trainer.train.call_args_list], [("grpo",), ("opd",)]
            )
            self.assertIn("GRPO solved 76", out.getvalue())
            self.assertIn("You called it!", out.getvalue())
            trainer.compare.assert_called_once()
            trainer.explain_tokens.assert_called_once()
