"""Unit tests for the trace reader and notebook panel, without GPU dependencies."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from lab.trace import _read_groups, _trace_html, display_trace, make_trace


class _Tokenizer:
    def decode(self, ids, **kwargs):
        return "".join(
            {30: "<b>north</b>", 31: " west", 32: "\n"}.get(token, "?") for token in ids
        )


def _group(group_id, rewards, version=0):
    return [
        {
            "is_validation": False,
            "group_id": group_id,
            "rollout_id": index,
            "status": "completed",
            "reward": reward,
            "advantage": reward - sum(rewards) / len(rewards),
            "turns": [
                {
                    "turn_id": 0,
                    "prompt_prefix_len": 0,
                    "prompt_delta_token_ids": [11, 12],
                    "completion_token_ids": [30, 31, 32],
                    "completion_logprobs": [-1.5, -2.5, -0.5],
                    "min_policy_version": version,
                    "max_policy_version": version,
                }
            ],
        }
        for index, reward in enumerate(rewards)
    ]


class TraceTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "rollout_samples.jsonl"

    def _record(self, *groups):
        self.path.write_text(
            "".join(json.dumps(row) + "\n" for group in groups for row in group),
            encoding="utf-8",
        )

    def test_prefers_complete_nonperfect_equal_reward_base_group(self):
        validation = _group(0, [0.0, 0.0])
        for row in validation:
            row["is_validation"] = True
        partial = _group(1, [0.0, 0.0])[:1]
        malformed = _group(2, [0.0, 0.0])
        malformed[0]["turns"][0]["completion_logprobs"] = [float("nan")] * 3
        wrong_prompt = _group(3, [0.0, 0.0])
        wrong_prompt[1]["turns"][0]["prompt_delta_token_ids"] = [11, 99]
        self._record(
            validation,
            partial,
            malformed,
            wrong_prompt,
            _group(4, [1.0, 1.0]),
            _group(5, [0.2, 0.2], 2),
            list(reversed(_group(6, [0.3, 0.3]))),
        )
        rows, _ = _read_groups(self.path, 2)
        self.assertEqual([row["group_id"] for row in rows], [6, 6])
        self.assertEqual([row["rollout_id"] for row in rows], [0, 1])

    def test_later_equal_reward_group_beats_unequal_base_group(self):
        self._record(_group(1, [0.0, 0.1]), _group(2, [0.2, 0.2], 4))
        rows, _ = _read_groups(self.path, 2)
        self.assertEqual(rows[0]["group_id"], 2)

    def test_no_complete_group_reports_capture_requirement(self):
        self._record(_group(1, [0.0, 0.0])[:1])
        with self.assertRaisesRegex(ValueError, "No valid complete 2-sibling"):
            _read_groups(self.path, 2)

    def test_rescore_uses_recorded_ids_skips_masked_label_and_chooses_signed_rollout(
        self,
    ):
        group = _group(7, [0.123456789, 0.123456789])
        group[1]["turns"][0]["completion_logprobs"][1] = float("-inf")
        self._record(group)
        with patch(
            "lab.trace._hf_rescore",
            return_value=(
                [[-1.0, -2.0, -3.0], [-1.0, -2.0, -3.0]],
                [[-0.9, -1.9, -2.9], [-1.5, -1.4, -2.0]],
                _Tokenizer(),
            ),
        ) as rescore:
            data = make_trace(self.path, "models", group_size=2)
        _, turns = rescore.call_args.args
        self.assertEqual(turns[1]["prompt_delta_token_ids"], [11, 12])
        self.assertEqual(turns[1]["completion_token_ids"], [30, 31, 32])
        self.assertEqual(data["rollout_id"], 1)
        self.assertTrue(data["equal_rewards"])
        self.assertTrue(data["is_policy_zero"])
        self.assertEqual(data["omitted_token_count"], 1)
        self.assertEqual(
            [
                (row["position"], row["token_id"], row["teacher_advantage"])
                for row in data["tokens"]
            ],
            [(1, 30, -0.5), (3, 32, 1.0)],
        )
        panel = _trace_html(data)
        self.assertIn("zero recorded GRPO advantages", panel)
        self.assertIn("0.123456789", panel)
        self.assertIn("&lt;b&gt;north&lt;/b&gt;", panel)
        self.assertNotIn("<b>north</b>", panel)
        self.assertIn("Offline base-checkpoint rescore", panel)

    def test_unequal_group_and_unknown_advantage_are_labeled(self):
        group = _group(3, [0.0, 0.5], 4)
        group[0]["advantage"] = None
        self._record(group)
        scores = [[-1, -2, -3], [-2, -3, -4]]
        with patch(
            "lab.trace._hf_rescore", return_value=(scores, scores, _Tokenizer())
        ):
            data = make_trace(self.path, "models", group_size=2)
        self.assertFalse(data["equal_rewards"])
        self.assertFalse(data["is_policy_zero"])
        self.assertEqual(data["policy_versions"], {"min": 4, "max": 4})
        self.assertIsNone(data["siblings"][0]["advantage"])
        panel = _trace_html(data)
        self.assertIn("Unequal recorded rewards", panel)
        self.assertIn("Offline base-checkpoint rescore", panel)
        self.assertIn("unavailable", panel)
        self.assertNotIn("zero recorded GRPO advantages", panel)

        try:
            import IPython.display
        except ImportError:
            return
        # Ten rows force the display to keep a late extreme and skip some positions.
        data["tokens"] = [
            {**data["tokens"][0], "position": i + 1, "teacher_advantage": float(i)}
            for i in range(10)
        ]
        output = self.path.with_suffix(".json")
        output.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
        with patch.object(IPython.display, "display") as show:
            selected = display_trace(output)
        self.assertEqual(len(selected), 8)
        self.assertEqual(selected[-1]["position"], 10)
        self.assertIn("8<small>pos. 10</small>", show.call_args.args[0].data)
        self.assertIsInstance(show.call_args.args[0], IPython.display.HTML)
