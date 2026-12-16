import unittest

from results.check_format import audit


def records():
    data = []
    for index, (seed, order) in enumerate(
        (
            (42, ["grpo", "opd"]),
            (43, ["opd", "grpo"]),
            (44, ["grpo", "opd"]),
            (42, ["opd", "grpo"]),
        )
    ):
        arms = {}
        for arm in order:
            series = [10, 32, 32, 10, 10, 10] if arm == "opd" else [10] * 6
            if index == 3:
                series = [10, 32, 10, 32, 10, 10]
            arms[arm] = {
                "status": "complete",
                "updates": 100,
                "validation": [
                    {
                        "step": step,
                        "puzzles": 128,
                        "solved": solved,
                        "valid": 116,
                        "solve_mask": "1" * solved + "0" * (128 - solved),
                    }
                    for step, solved in zip(range(0, 101, 20), series, strict=True)
                ],
            }
        data.append(
            {
                "task": "prism",
                "split": "dev",
                "seed": seed,
                "evaluation_seed": 42,
                "order": order,
                "lab_sha256": "same",
                "arms": arms,
            }
        )
    return data


class FormatStudyTests(unittest.TestCase):
    def test_gate_counts_consecutive_solves_and_exact_validity_boundaries(self):
        pairs = records()
        checks = pairs[0]["arms"]["grpo"]["validation"]
        checks[0]["valid"] = 63
        checks[1]["valid"] = 64
        self.assertEqual(audit(pairs), (3, []))

        checks[1]["valid"] = 63
        checks[-1]["valid"] = 115
        confirmations, failures = audit(pairs)
        self.assertEqual(confirmations, 3)
        self.assertEqual(len(failures), 2)
        self.assertIn("sustained format failure", failures[0])
        self.assertIn("115/128 valid", failures[1])

    def test_gate_fails_on_too_few_confirmations_or_an_incomplete_arm(self):
        pairs = records()
        check = pairs[0]["arms"]["opd"]["validation"][2]
        check.update(solved=31, solve_mask="1" * 31 + "0" * 97)
        confirmations, failures = audit(pairs)
        self.assertEqual(confirmations, 2)
        self.assertIn("at least three", failures[0])

        pairs = records()
        pairs[2]["arms"]["grpo"] = {"status": "failed"}
        self.assertEqual(audit(pairs), (3, ["Pair 3 seed 44 grpo: failed"]))

    def test_audit_checks_launch_order_seed_and_solve_mask(self):
        pairs = records()
        pairs[-1]["order"].reverse()
        with self.assertRaisesRegex(ValueError, "launch order"):
            audit(pairs)

        pairs = records()
        pairs[1]["evaluation_seed"] = 43
        with self.assertRaisesRegex(ValueError, "development suite"):
            audit(pairs)

        pairs = records()
        pairs[2]["arms"]["opd"]["validation"][1]["solve_mask"] = "0" * 128
        with self.assertRaisesRegex(ValueError, "invalid counts"):
            audit(pairs)


if __name__ == "__main__":
    unittest.main()
