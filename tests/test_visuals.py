"""Verify that workshop panels render without revealing solutions."""

from unittest import TestCase
from unittest.mock import patch

from lab.tasks import make_puzzle
from lab.visuals import display_round, round_html


class TestVisuals(TestCase):
    def test_all_rounds_render(self):
        for task, heading in (
            ("vault", "Vault Run"), ("monster", "Monster Match"), ("cipher", "Cipher Heist")
        ):
            with self.subTest(task=task):
                puzzle = make_puzzle(task, "play", 0, 42)
                panel = round_html(puzzle)
                self.assertIn(heading, panel)
                self.assertIn("Mission brief", panel)
                self.assertIn("<svg", panel)
                self.assertNotIn('class="lab-result"', panel)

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
            "metadata": {"board": ["SKE"], "start": [0, 0], "key": [0, 1], "exit": [0, 2]},
        }
        with patch(
            "lab.visuals.score", return_value={"solved": True, "progress": 1.0, "path": [[0, 0], [0, 1]]}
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
        self.assertIn(f'of {puzzle["metadata"]["budget"]} moves taken', panel)
