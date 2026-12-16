import unittest

from lab.tasks import make_puzzle, score


class PinTests(unittest.TestCase):
    def test_puzzles_can_be_solved_from_visible_clues(self):
        for i in range(128):
            pin = make_puzzle("keypad", "dev", i)
            m = pin["metadata"]
            self.assertEqual(len(set(m["key"].values())), 10)
            self.assertEqual(pin["answer"], "".join(m["key"][k] for k in m["sequence"]))
            loot = make_puzzle("loot", "dev", i)
            self.assertEqual(
                loot["answer"],
                "".join(
                    c["digit"]
                    for c in loot["metadata"]["chests"]
                    if c["kind"] == "GOLD"
                ),
            )

    def test_midnight_vault_preserves_repeated_colors_and_leading_zeros(self):
        examples = [make_puzzle("night", "dev", i) for i in range(128)]
        self.assertTrue(any(p["answer"].startswith("0") for p in examples))
        self.assertTrue(any(len(set(p["answer"])) < 9 for p in examples))
        for p in examples:
            key, colors = p["metadata"]["key"], p["metadata"]["sequence"]
            self.assertEqual(len(colors), 9)
            self.assertEqual(p["answer"], "".join(key[c] for c in colors))
            self.assertFalse(score(p, p["answer"][1:])["valid"])

    def test_partial_credit_requires_a_complete_pin(self):
        for task in ("loot", "keypad"):
            p = make_puzzle(task, "play", 17)
            p["answer"] = "0123456"
            for wrong in [
                "0123456!",
                "PIN: 0123456",
                "012345",
                "123456",
                "01234567",
                " 012 3456",
                "０１２３４５６",
            ]:
                grade = score(p, wrong)
                self.assertFalse(grade["valid"])
                self.assertEqual(grade["progress"], 0)
            self.assertTrue(score(p, " 0123456\n")["solved"])
            near = score(p, "0123459")
            self.assertFalse(near["solved"])
            self.assertEqual(near["matches"], [True] * 6 + [False])
            self.assertAlmostEqual(near["progress"], 6 / 7)
