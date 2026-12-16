import json
import re
import unittest

from lab.tasks import SPLITS, TASKS, make_puzzle, score


class PuzzleContractTests(unittest.TestCase):
    def test_splits_have_128_playable_puzzles_and_disjoint_source_families(self):
        for task in TASKS:
            with self.subTest(task=task):
                seen = {}
                for split in SPLITS:
                    puzzles = [make_puzzle(task, split, index) for index in range(128)]
                    self.assertEqual(len({p["id"] for p in puzzles}), len(puzzles))
                    self.assertEqual(len({p["prompt"] for p in puzzles}), len(puzzles))
                    # Check a second seed in each split as well. Seed affects
                    # the generated variants, not ownership of source families.
                    for puzzle in puzzles + [
                        make_puzzle(task, split, index, seed=17) for index in range(16)
                    ]:
                        family = puzzle["metadata"]["family"]
                        self.assertEqual(seen.setdefault(family, split), split)
                        self.assertEqual(puzzle, json.loads(json.dumps(puzzle)))
                        self.assertLessEqual(len(puzzle["answer"]), 64)
                        feedback = score(puzzle, puzzle["answer"])
                        self.assertEqual(feedback, json.loads(json.dumps(feedback)))
                        self.assertEqual(feedback["solved"], 1)
                        self.assertEqual(feedback["progress"], 1.0)
                        self.assertTrue(feedback["valid"])

    def test_puzzles_are_repeatable(self):
        for task in TASKS:
            with self.subTest(task=task):
                first = make_puzzle(task, "play", 77)
                self.assertEqual(first, make_puzzle(task, "play", 77))
                self.assertNotEqual(
                    first["prompt"], make_puzzle(task, "play", 77, seed=11)["prompt"]
                )

    def test_bad_task_split_or_index_raises(self):
        for args in (
            ("unknown", "play", 0),
            ("vault", "unknown", 0),
            ("vault", "play", -1),
            ("vault", "play", True),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                make_puzzle(*args)

    def test_empty_responses_are_invalid(self):
        for task in TASKS:
            with self.subTest(task=task):
                result = score(make_puzzle(task, "play", 0), "")
                self.assertEqual(
                    (result["solved"], result["progress"], result["valid"]),
                    (0, 0.0, False),
                )


class VaultTests(unittest.TestCase):
    def setUp(self):
        self.puzzle = {
            "task": "vault",
            "answer": "RRL",
            "metadata": {
                "board": ["SEK..", "#....", ".....", ".....", "....."],
                "start": [0, 0],
                "exit": [0, 1],
                "key": [0, 2],
                "budget": 5,
            },
        }

    def test_may_cross_exit_before_key_but_must_finish_there_after_key(self):
        before_key = score(self.puzzle, "R")
        self.assertTrue(before_key["reaches_exit"])
        self.assertFalse(before_key["has_key"])
        self.assertEqual(before_key["solved"], 0)
        after_key = score(self.puzzle, "RRL")
        self.assertTrue(after_key["has_key"])
        self.assertEqual(after_key["path"], [[0, 0], [0, 1], [0, 2], [0, 1]])
        self.assertEqual(after_key["solved"], 1)

    def test_accepts_a_valid_detour_and_rejects_wall_bounds_or_budget(self):
        self.assertEqual(score(self.puzzle, "RRDLLU")["solved"], 0)
        detour = score(self.puzzle, "RRDUL")
        self.assertEqual(detour["solved"], 1)
        self.assertEqual(detour["legal_moves"], 5)
        for attempt in ("D", "U", "RRDUDUL"):
            with self.subTest(attempt=attempt):
                result = score(self.puzzle, attempt)
                self.assertFalse(result["valid"])
                self.assertEqual(result["solved"], 0)


class MonsterTests(unittest.TestCase):
    def test_scores_follow_prompt_rules_and_all_labels_can_win(self):
        winning_labels = set()
        for index in range(128):
            puzzle = make_puzzle("monster", "dev", index)
            meta = puzzle["metadata"]
            expected = {}
            for move in meta["moves"]:
                value = move["power"]
                if move["element"] == meta["weakness"]:
                    value += 4
                if move["element"] == meta["resistance"]:
                    value -= 3
                if move["element"] == meta["weather_boost"]:
                    value += 2
                if move["style"] == meta["armor_style"]:
                    value += meta["armor_bonus"]
                expected[move["label"]] = value
            self.assertEqual(meta["scores"], expected)
            best = max(expected.values())
            self.assertEqual(
                [label for label, value in expected.items() if value == best],
                [puzzle["answer"]],
            )
            winning_labels.add(puzzle["answer"])
            lower = next(label for label, value in expected.items() if value < best)
            self.assertLess(score(puzzle, lower)["progress"], 1.0)
            self.assertFalse(score(puzzle, "AB")["valid"])
        self.assertEqual(winning_labels, set("ABCD"))

    def test_explicit_final_answer_works(self):
        puzzle = make_puzzle("monster", "play", 0)
        feedback = score(puzzle, f"I score each move.\nAnswer: {puzzle['answer']}.")
        self.assertEqual(feedback["solved"], 1)


class CipherTests(unittest.TestCase):
    def test_cipher_types_decode_to_the_expected_phrase(self):
        seen = set()
        for index in range(5):
            puzzle = make_puzzle("cipher", "test", index)
            meta = puzzle["metadata"]
            cipher, text, key = (
                meta[field] for field in ("cipher", "ciphertext", "key")
            )
            seen.add(cipher)
            if cipher == "Caesar":
                shift = int(re.search(r"\d+", key).group())
                decoded = "".join(
                    chr((ord(char) - ord("A") - shift) % 26 + ord("A"))
                    if char.isalpha()
                    else char
                    for char in text
                )
            elif cipher == "Atbash":
                decoded = "".join(
                    chr(ord("Z") - (ord(char) - ord("A"))) if char.isalpha() else char
                    for char in text
                )
            elif cipher == "A1Z26":
                decoded = " ".join(
                    "".join(chr(64 + int(value)) for value in word.split("-"))
                    for word in text.split(" / ")
                )
            elif cipher == "Emoji substitution":
                mapping = dict(
                    pair.split("=") for pair in key.split("Key: ", 1)[1].split()
                )
                decoded = " ".join(
                    "".join(mapping[symbol] for symbol in word.split())
                    for word in text.split(" / ")
                )
            else:
                decoded = " ".join(word[::-1] for word in text.split())
            self.assertEqual(decoded, puzzle["answer"])
        self.assertEqual(
            seen, {"Caesar", "Atbash", "A1Z26", "Emoji substitution", "Reversed words"}
        )

    def test_case_and_punctuation_are_permitted_and_near_misses_are_partial(self):
        puzzle = make_puzzle("cipher", "train", 0)
        answer = puzzle["answer"]
        self.assertEqual(score(puzzle, answer.lower() + ".")["solved"], 1)
        self.assertEqual(
            score(puzzle, f"<think>work</think>\nAnswer: {answer}")["solved"], 1
        )
        feedback = score(puzzle, answer[:-1])
        self.assertEqual(feedback["solved"], 0)
        self.assertGreater(feedback["progress"], 0.0)
        self.assertLess(feedback["progress"], 1.0)


if __name__ == "__main__":
    unittest.main()
