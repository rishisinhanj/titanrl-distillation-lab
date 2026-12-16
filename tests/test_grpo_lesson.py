"""Compare the hands-on GRPO exercise with Prism Lock's actual scoring."""

import unittest
from pathlib import Path

from lab.grpo_lesson import EXAMPLE, group_html, score_group
from lab.tasks import make_puzzle, score


class GroupLessonTests(unittest.TestCase):
    def test_same_guess_can_be_encouraged_discouraged_or_neutral(self):
        for group, expected_mean, expected_a in (
            (EXAMPLE, 0.100, 0.100),
            ((*EXAMPLE[:-1], 5), 0.225, -0.025),
            ((3,) * 8, 0.200, 0.000),
        ):
            with self.subTest(group=group):
                rewards, average, advantages = score_group(group)
                self.assertAlmostEqual(rewards[0], 0.2)
                self.assertAlmostEqual(average, expected_mean)
                self.assertAlmostEqual(advantages[0], expected_a)
                self.assertAlmostEqual(sum(advantages), 0)

    def test_every_match_count_agrees_with_game_scorer_and_weights(self):
        puzzle = make_puzzle("prism", "play", 0, 42)
        pin = puzzle["answer"]
        wrong = "".join(str((int(d) + 1) % 10) for d in pin)
        for count in range(6):
            with self.subTest(count=count):
                result = score(puzzle, pin[:count] + wrong[count:])
                expected = (result["solved"] + 0.5 * result["progress"]) / 1.5
                rewards, _, advantages = score_group([count] * 8)
                self.assertEqual(rewards, [expected] * 8)
                self.assertEqual(advantages, [0] * 8)

    def test_bad_counts_are_rejected(self):
        for counts in ([1], [0] * 9, [6] * 8, [-1] * 8, [1.5] * 8, [True] * 8):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                score_group(counts)

    def test_standalone_lesson_uses_the_same_three_worked_cases(self):
        html = group_html()
        self.assertEqual(html.count('class="attempt"'), 24)
        self.assertIn("−0.025 · Discourage guess A", html)
        self.assertIn("0.000 · No preference for guess A", html)
        self.assertIn("+0.100 · Encourage guess A", html)
        page = Path(__file__).resolve().parents[1] / "docs/prism-lock.html"
        self.assertIn(html, page.read_text(encoding="utf-8"))
