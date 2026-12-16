"""Verify that workshop panels render without revealing solutions."""

from unittest import TestCase
from unittest.mock import patch

from lab.tasks import make_puzzle
from lab.visuals import display_round, round_html


class TestVisuals(TestCase):
    def test_all_rounds_render(self):
        for task, heading in (
            ("keypad", "Vault Code"),
            ("loot", "Treasure Sweep"),
            ("vault", "Vault Run"),
            ("monster", "Monster Match"),
            ("cipher", "Cipher Heist"),
        ):
            with self.subTest(task=task):
                puzzle = make_puzzle(task, "play", 0, 42)
                panel = round_html(puzzle)
                self.assertIn(heading, panel)
                self.assertIn(
                    "Exact model prompt"
                    if task in {"keypad", "loot"}
                    else "Mission brief",
                    panel,
                )
                self.assertIn("<svg", panel)
                self.assertNotIn('class="lab-result"', panel)

    def test_code_panels_keep_solution_hidden_and_mark_attempts(self):
        for task in ("keypad", "loot"):
            with self.subTest(task=task):
                puzzle = make_puzzle(task, "play", 0, 42)
                solution = puzzle["answer"]
                panel = round_html(puzzle)
                self.assertNotIn(solution, panel)
                self.assertEqual(panel.count(">Empty</span>"), 7)
                self.assertIn(
                    "Color sequence" if task == "keypad" else "Chest row", panel
                )

                wrong_digit = "0" if solution[0] != "0" else "1"
                attempt = wrong_digit + solution[1:]
                scored = round_html(puzzle, attempt)
                self.assertIn("6 of 7 digits matched", scored)
                self.assertEqual(scored.count('class="lab-cell lab-hit"'), 6)
                self.assertEqual(scored.count('class="lab-cell lab-miss"'), 1)
                self.assertNotIn(solution, scored)

                solved = round_html(puzzle, solution)
                self.assertIn("Unlocked", solved)
                self.assertEqual(solved.count('class="lab-cell lab-hit"'), 7)

    def test_midnight_vault_keeps_repeated_colors_in_nine_slots(self):
        puzzle = {
            "task": "night",
            "prompt": "Read the nine colors in order.",
            "answer": "121212121",
            "metadata": {
                "key": {"red": "1", "blue": "2"},
                "sequence": ["red", "blue"] * 4 + ["red"],
                "length": 9,
            },
        }
        panel = round_html(puzzle)
        self.assertIn("Midnight Vault", panel)
        self.assertIn('class="titan-lab lab-night"', panel)
        self.assertEqual(panel.count(">Red</span>"), 6)
        self.assertEqual(panel.count(">Blue</span>"), 5)
        self.assertEqual(panel.count(">Empty</span>"), 9)
        self.assertNotIn(puzzle["answer"], panel)

        with patch(
            "lab.visuals.score",
            return_value={
                "solved": False,
                "valid": True,
                "prediction": "021212121",
                "matches": [False] + [True] * 8,
                "progress": 8 / 9,
                "matched_digits": 8,
                "total_digits": 9,
            },
        ):
            scored = round_html(puzzle, "021212121")
        self.assertIn("8 of 9 digits matched", scored)
        self.assertEqual(scored.count('class="lab-cell lab-hit"'), 8)
        self.assertEqual(scored.count('class="lab-cell lab-miss"'), 1)
        self.assertIn('aria-label="Slot 1: 0, miss"', scored)
        self.assertIn('aria-label="Slot 9: 1, match"', scored)
        self.assertNotIn(puzzle["answer"], scored)

    def test_cipher_does_not_reveal_plaintext(self):
        puzzle = {
            "task": "cipher",
            "answer": "UNREVEALED PHRASE",
            "prompt": "Decode <this>.",
            "metadata": {
                "cipher": "Caesar",
                "key": 3,
                "ciphertext": "DWWDFKHG QRWH",
                "plaintext": "UNREVEALED PHRASE",
            },
        }
        panel = round_html(puzzle)
        self.assertNotIn("UNREVEALED PHRASE", panel)
        self.assertIn("DWWDFKHG QRWH", panel)
        self.assertIn("Decode &lt;this&gt;.", panel)

    def test_vault_attempt_draws_path_without_executing_response(self):
        puzzle = {
            "task": "vault",
            "prompt": "Reach the exit.",
            "metadata": {
                "board": ["SKE"],
                "start": [0, 0],
                "key": [0, 1],
                "exit": [0, 2],
            },
        }
        with patch(
            "lab.visuals.score",
            return_value={"solved": True, "progress": 1.0, "path": [[0, 0], [0, 1]]},
        ):
            panel = round_html(puzzle, '<script>alert("caught")</script>')
        self.assertIn("Unlocked", panel)
        self.assertIn("100%", panel)
        self.assertIn("<polyline", panel)
        self.assertIn("&lt;script&gt;", panel)
        self.assertNotIn("<script>", panel)

    def test_display_round_uses_notebook_html(self):
        try:
            import IPython.display
        except ImportError:
            self.skipTest("IPython is only required for Jupyter rendering")

        with patch.object(IPython.display, "display") as show:
            display_round(make_puzzle("vault", "play", 0, 42))
        self.assertEqual(show.call_count, 1)
        self.assertIsInstance(show.call_args.args[0], IPython.display.HTML)

    def test_invalid_vault_route_reports_completed_moves(self):
        puzzle = make_puzzle("vault", "play", 0, 42)
        panel = round_html(puzzle, "U" * (puzzle["metadata"]["budget"] + 1))
        self.assertIn("Check the route and move format", panel)
        self.assertIn(f"of {puzzle['metadata']['budget']} moves taken", panel)
