"""Independently solve and grade Prism Lock puzzles using their visible clues."""

import re
import unittest
from collections import Counter
from itertools import permutations

from lab.tasks import SPLITS, _family_split, make_puzzle, score

_CLUE = re.compile(
    r"\s*([a-z]+)[ ,]+([a-z]+)\s*[:=]\s*\{?\s*([0-9])[ ,]+([0-9])\s*\}?\s*"
)
_SEQUENCE = re.compile(r"\s*Sequence:\s*(.+)")


def _visible_evidence(prompt):
    clues = []
    sequence = None
    for line in prompt.splitlines():
        clue = _CLUE.fullmatch(line)
        if clue:
            left, right, first, second = clue.groups()
            clues.append((frozenset((left, right)), frozenset((first, second))))
        ordering = _SEQUENCE.fullmatch(line)
        if ordering:
            if sequence is not None:
                raise ValueError("More than one displayed PIN sequence")
            sequence = re.findall(r"[a-z]+", ordering[1])
    return clues, sequence


def _brute_force(clues):
    colors = sorted({color for pair, _ in clues for color in pair})
    digits = sorted({digit for _, pair in clues for digit in pair})
    solutions = []
    for assignment in permutations(digits):
        candidate = dict(zip(colors, assignment, strict=True))
        if all(
            {candidate[color] for color in pair} == allowed for pair, allowed in clues
        ):
            solutions.append(candidate)
    return solutions


class PrismTests(unittest.TestCase):
    def test_visible_clues_form_one_ring_and_determine_the_answer(self):
        for index in range(12):
            with self.subTest(index=index):
                puzzle = make_puzzle("prism", "dev", index)
                meta = puzzle["metadata"]
                count = meta["length"]
                self.assertIn(count, (5, 6))
                self.assertEqual(len(meta["clues"]), count)
                for clue in meta["clues"]:
                    self.assertEqual(len(clue["colors"]), 2)
                    self.assertEqual(len(clue["digits"]), 2)
                clues, sequence = _visible_evidence(puzzle["prompt"])
                self.assertEqual(len(clues), count)
                self.assertEqual(sequence, meta["sequence"])
                self.assertEqual(len(sequence), count)
                self.assertEqual(
                    Counter(clues),
                    Counter(
                        (frozenset(clue["colors"]), frozenset(clue["digits"]))
                        for clue in meta["clues"]
                    ),
                )

                neighbors = {}
                for colors, digits in clues:
                    self.assertEqual(len(colors), 2)
                    self.assertEqual(len(digits), 2)
                    left, right = colors
                    neighbors.setdefault(left, set()).add(right)
                    neighbors.setdefault(right, set()).add(left)
                self.assertEqual(len(neighbors), count)
                self.assertEqual(
                    len({digit for _, digits in clues for digit in digits}), count
                )
                self.assertTrue(
                    all(len(adjacent) == 2 for adjacent in neighbors.values())
                )
                seen = set()
                pending = [next(iter(neighbors))]
                while pending:
                    color = pending.pop()
                    if color not in seen:
                        seen.add(color)
                        pending.extend(neighbors[color] - seen)
                self.assertEqual(seen, set(neighbors))
                self.assertTrue(set(sequence) <= seen)

                solutions = _brute_force(clues)
                self.assertEqual(len(solutions), 1)
                for color in neighbors:
                    pairs = [digits for colors, digits in clues if color in colors]
                    self.assertEqual(pairs[0] & pairs[1], {solutions[0][color]})
                self.assertEqual(
                    puzzle["answer"], "".join(solutions[0][color] for color in sequence)
                )
                self.assertNotIn(puzzle["answer"], puzzle["prompt"])
                text_outside_clues = "\n".join(
                    line
                    for line in puzzle["prompt"].splitlines()
                    if not _CLUE.fullmatch(line)
                )
                for color, digit in solutions[0].items():
                    self.assertNotRegex(
                        text_outside_clues, rf"\b{color}\s*[=:]\s*{digit}\b"
                    )

    def test_repeated_grading_and_strict_answer_format(self):
        puzzle = make_puzzle("prism", "dev", 0)
        answer = puzzle["answer"]
        correct = score(puzzle, answer)
        self.assertEqual(
            (correct["solved"], correct["progress"], correct["valid"]), (1, 1.0, True)
        )
        wrong_answer = str((int(answer[0]) + 1) % 10) + answer[1:]
        partial = score(puzzle, wrong_answer)
        self.assertEqual(score(puzzle, wrong_answer), partial)
        self.assertTrue(partial["valid"])
        self.assertEqual(partial["solved"], 0)
        self.assertEqual(partial["matches"], [False] + [True] * (len(answer) - 1))
        self.assertAlmostEqual(partial["progress"], (len(answer) - 1) / len(answer))
        for invalid in (
            "",
            answer[:-1],
            "PIN " + answer,
            " ".join(answer),
            "９" * len(answer),
        ):
            with self.subTest(invalid=invalid):
                feedback = score(puzzle, invalid)
                self.assertEqual(
                    (feedback["solved"], feedback["progress"], feedback["valid"]),
                    (0, 0.0, False),
                )

    def test_split_membership_is_deterministic_and_pin_families_are_disjoint(self):
        families = {}
        for split in SPLITS:
            for seed in (42, 23):
                for index in range(12):
                    with self.subTest(split=split, seed=seed, index=index):
                        puzzle = make_puzzle("prism", split, index, seed)
                        self.assertEqual(
                            puzzle, make_puzzle("prism", split, index, seed)
                        )
                        self.assertEqual(puzzle["task"], "prism")
                        self.assertEqual(puzzle["split"], split)
                        family = puzzle["metadata"]["family"]
                        self.assertEqual(family, puzzle["answer"])
                        self.assertEqual(_family_split("pin", family), split)
                        self.assertEqual(families.setdefault(family, split), split)


class FreshSuiteTests(unittest.TestCase):
    def test_followup_uses_no_pins_from_the_original_study(self):
        from lab.tasks import evaluation_seed

        def pins(seed):
            return {make_puzzle("prism", "test", i, seed)["answer"] for i in range(128)}

        seed = evaluation_seed("prism", "test", 43)
        self.assertEqual(seed, evaluation_seed("prism", "test", 44))
        self.assertEqual(len(pins(seed)), 128)
        self.assertFalse(pins(seed) & pins(42))
        self.assertEqual(evaluation_seed("prism", "dev", 44), 42)
