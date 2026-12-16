"""Inspect teacher feedback on a recorded, single-turn TitanRL puzzle batch."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from html import escape
from pathlib import Path

STUDENT = "Qwen3-1.7B"
TEACHER = "Qwen3-8B"
_NON_TRAINABLE = {
    "dropped",
    "error_infra",
    "error_unknown",
    "first_prompt_too_long",
    "ongoing",
}
_SIGNAL_EPS = 1e-5


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _token_ids(values):
    return (
        isinstance(values, list)
        and bool(values)
        and all(type(value) is int and value >= 0 for value in values)
    )


def _valid_turn(rollout):
    turns = rollout.get("turns")
    if (
        rollout.get("status") in _NON_TRAINABLE
        or not _finite(rollout.get("reward"))
        or not isinstance(turns, list)
        or len(turns) != 1
    ):
        return None
    turn = turns[0]
    if not isinstance(turn, dict):
        return None
    prompt = turn.get("prompt_delta_token_ids")
    completion = turn.get("completion_token_ids")
    logged = turn.get("completion_logprobs")
    if (
        turn.get("turn_id") != 0
        or turn.get("prompt_prefix_len") != 0
        or turn.get("prompt_delta_images")
        or not _token_ids(prompt)
        or not _token_ids(completion)
        or not isinstance(logged, list)
        or len(logged) != len(completion)
        or not any(_finite(value) for value in logged)
    ):
        return None
    return turn


def _base_policy(turn):
    return turn.get("min_policy_version") == turn.get("max_policy_version") == 0


def _read_groups(path, group_size):
    if group_size < 2:
        raise ValueError("group-size must be at least 2")
    groups = defaultdict(list)
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rollout = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: invalid rollout JSON") from error
            if not isinstance(rollout, dict):
                raise TypeError(f"{path}:{number}: expected a rollout object")
            if (
                rollout.get("is_validation") is False
                and type(rollout.get("group_id")) is int
            ):
                groups[rollout["group_id"]].append(rollout)

    candidates = []
    for group_id, group in groups.items():
        if (
            len(group) != group_size
            or any(type(row.get("rollout_id")) is not int for row in group)
            or {row["rollout_id"] for row in group} != set(range(group_size))
        ):
            continue
        rows = sorted(group, key=lambda row: row["rollout_id"])
        turns = [_valid_turn(row) for row in rows]
        if any(turn is None for turn in turns):
            continue
        prompt = turns[0]["prompt_delta_token_ids"]
        if any(turn["prompt_delta_token_ids"] != prompt for turn in turns):
            continue
        equal_rewards = len({row["reward"] for row in rows}) == 1
        policy_zero = all(_base_policy(turn) for turn in turns)
        non_perfect = any(row["reward"] < 1 for row in rows)
        rank = (not equal_rewards, not non_perfect, not policy_zero, group_id)
        candidates.append((rank, rows, turns))

    if not candidates:
        raise ValueError(
            f"No valid complete {group_size}-sibling training group in {path}. "
            "Use a finished lab run with all rollouts, token IDs, and token logprobs recorded."
        )
    _, rows, turns = min(candidates, key=lambda candidate: candidate[0])
    return rows, turns


def _hf_rescore(model_dir, turns):
    """Return one score list per completion, keeping the original token IDs."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("The offline trace needs one PyTorch GPU on ROCm or CUDA.")
    paths = [Path(model_dir) / name for name in (STUDENT, TEACHER)]
    if missing := [str(path) for path in paths if not (path / "config.json").is_file()]:
        raise FileNotFoundError(
            "Missing base checkpoint files in " + ", ".join(missing)
        )
    tokenizer, teacher_tokenizer = (
        AutoTokenizer.from_pretrained(path, local_files_only=True) for path in paths
    )
    if tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
        raise ValueError(
            "The student and teacher must have identical token-to-ID mappings."
        )

    scores = []
    for path in paths:
        model = (
            AutoModelForCausalLM.from_pretrained(
                path, torch_dtype=torch.bfloat16, local_files_only=True
            )
            .to("cuda")
            .eval()
        )
        model_scores = []
        with torch.inference_mode():
            for turn in turns:
                prompt = turn["prompt_delta_token_ids"]
                completion = turn["completion_token_ids"]
                # Prompt's final position predicts completion[0]. Keep exactly the
                # last len(completion) logits after dropping the last input token.
                inputs = torch.tensor([prompt + completion[:-1]], device="cuda")
                labels = torch.tensor(completion, device="cuda")
                logits = (
                    model(
                        input_ids=inputs,
                        use_cache=False,
                        logits_to_keep=len(completion),
                    )
                    .logits[0]
                    .float()
                )
                logprobs = logits.log_softmax(dim=-1).gather(1, labels[:, None])
                model_scores.append(logprobs.squeeze(1).cpu().tolist())
                del logits, logprobs
        scores.append(model_scores)
        del model
        torch.cuda.empty_cache()
    return scores[0], scores[1], tokenizer


def _token_rows(turn, student_scores, teacher_scores, tokenizer):
    tokens = []
    for position, (token_id, rollout_score, student_score, teacher_score) in enumerate(
        zip(
            turn["completion_token_ids"],
            turn["completion_logprobs"],
            student_scores,
            teacher_scores,
            strict=True,
        )
    ):
        # TitanRL excludes generated labels whose generator logprob isn't finite.
        if not all(
            _finite(value) for value in (rollout_score, student_score, teacher_score)
        ):
            continue
        piece = tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
        if "\ufffd" in piece:
            piece = tokenizer.convert_ids_to_tokens(token_id)
        tokens.append(
            {
                "position": position + 1,
                "token_id": token_id,
                "text": piece,
                "rollout_logprob": rollout_score,
                "student_logprob": student_score,
                "teacher_logprob": teacher_score,
                "teacher_advantage": teacher_score - student_score,
            }
        )
    return tokens


def _signal_rank(tokens, index):
    values = [row["teacher_advantage"] for row in tokens]
    positive = any(value > _SIGNAL_EPS for value in values)
    negative = any(value < -_SIGNAL_EPS for value in values)
    return positive and negative, positive or negative, -index


def make_trace(rollouts, models, *, group_size=8):
    """Use a complete real rollout group and rescore its actual completions."""
    siblings, turns = _read_groups(rollouts, group_size)
    student, teacher, tokenizer = _hf_rescore(models, turns)
    scored = [
        _token_rows(turn, student_scores, teacher_scores, tokenizer)
        for turn, student_scores, teacher_scores in zip(
            turns, student, teacher, strict=True
        )
    ]
    eligible = [index for index, tokens in enumerate(scored) if tokens]
    if not eligible:
        raise ValueError(
            "The offline models produced no finite scores on usable generated tokens."
        )
    selected = max(eligible, key=lambda index: _signal_rank(scored[index], index))
    representative = siblings[selected]
    turn = turns[selected]
    equal_rewards = len({row["reward"] for row in siblings}) == 1
    policy_zero = all(_base_policy(item) for item in turns)
    return {
        "rollouts_source": str(rollouts),
        "group_id": representative["group_id"],
        "rollout_id": representative["rollout_id"],
        "equal_rewards": equal_rewards,
        "is_policy_zero": policy_zero,
        "policy_versions": {
            "min": turn.get("min_policy_version"),
            "max": turn.get("max_policy_version"),
        },
        "rescore": {
            "student": STUDENT,
            "teacher": TEACHER,
            "temperature": 1.0,
            "kl_coef": 1.0,
        },
        "siblings": [
            {
                "rollout_id": row["rollout_id"],
                "reward": row["reward"],
                "advantage": row.get("advantage")
                if _finite(row.get("advantage"))
                else None,
            }
            for row in siblings
        ],
        "completion": tokenizer.decode(
            turn["completion_token_ids"], skip_special_tokens=True
        ),
        "omitted_token_count": len(turn["completion_token_ids"])
        - len(scored[selected]),
        "tokens": scored[selected],
    }


def _display_rows(tokens, limit=8):
    if len(tokens) <= limit:
        return tokens
    high = max(range(len(tokens)), key=lambda i: tokens[i]["teacher_advantage"])
    low = min(range(len(tokens)), key=lambda i: tokens[i]["teacher_advantage"])
    displayed = {high, low}
    for index in range(len(tokens)):
        if len(displayed) == limit:
            break
        displayed.add(index)
    return [tokens[index] for index in sorted(displayed)]


def _trace_html(data):
    def safe(value):
        return escape(str(value))

    def score(value):
        return f"{value:+.3f}" if _finite(value) else "unavailable"

    rescore = data["rescore"]
    versions = data["policy_versions"]
    siblings = data["siblings"]
    group_result = (
        "Equal recorded rewards"
        if data["equal_rewards"]
        else "Unequal recorded rewards"
    )
    if data["equal_rewards"] and all(
        row["advantage"] is not None and abs(row["advantage"]) <= 1e-12
        for row in siblings
    ):
        group_result += " and zero recorded GRPO advantages."
    elif data["equal_rewards"]:
        group_result += ". See the recorded advantages below."
    else:
        group_result += ". This group can also provide a task-reward signal."
    if not data["is_policy_zero"]:
        group_result += " No preferred complete policy-0 group was available."
    rows = _display_rows(data["tokens"])
    reward_rows = "".join(
        "<tr>"
        f'<td class="trace-left">{safe(row["rollout_id"])}</td>'
        f'<td title="Recorded scalar reward">{safe(row["reward"])}</td>'
        f"<td>{safe(row['advantage']) if row['advantage'] is not None else 'unavailable'}</td>"
        "</tr>"
        for row in siblings
    )
    token_rows = ""
    for row_index, row in enumerate(rows, start=1):
        advantage = row["teacher_advantage"]
        color = (
            "trace-positive"
            if advantage > _SIGNAL_EPS
            else ("trace-negative" if advantage < -_SIGNAL_EPS else "")
        )
        token_rows += (
            "<tr>"
            f'<td class="trace-left">{row_index}<small>pos. {safe(row["position"])}</small></td>'
            f'<td class="trace-left"><code>{safe(repr(row["text"]))}</code>'
            f"<small>#{safe(row['token_id'])}</small></td>"
            f"<td>{score(row['rollout_logprob'])}</td>"
            f"<td>{score(row['student_logprob'])}</td>"
            f"<td>{score(row['teacher_logprob'])}</td>"
            f'<td class="{color}">{score(advantage)}</td>'
            "</tr>"
        )
    return f"""
<style>
.titan-trace{{max-width:900px;margin:1rem 0;color:#eef4ff;background:#101827;
  border:1px solid #395175;border-radius:16px;font:14px/1.5 system-ui,sans-serif}}
.titan-trace header{{padding:15px 20px;background:#17283f;border-radius:16px 16px 0 0}}
.titan-trace h3,.titan-trace p{{margin:.35rem 0}}
.titan-trace .trace-body{{padding:12px 20px}}
.titan-trace .trace-grid{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,3fr);
  gap:16px;margin-top:12px;align-items:start}}
.titan-trace .trace-scroll{{overflow:auto}}
.titan-trace table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
.titan-trace th,.titan-trace td{{padding:5px 6px;text-align:right;border-bottom:1px solid #395175}}
.titan-trace .trace-left{{text-align:left}}
.titan-trace .trace-positive{{color:#9eebc6;font-weight:650}}
.titan-trace .trace-negative{{color:#ffb7ab;font-weight:650}}
.titan-trace small{{display:block;color:#bdd1ee}}
.titan-trace .trace-text{{white-space:pre-wrap;overflow-wrap:anywhere}}
@media(max-width:680px){{.titan-trace .trace-grid{{grid-template-columns:1fr}}}}
</style>
<section class="titan-trace">
  <header><h3>Teacher feedback on a real rollout</h3>
  <p>Group {safe(data["group_id"])} &middot; Rollout {safe(data["rollout_id"])}
     &middot; Recorded policy versions {safe(versions["min"])} to {safe(versions["max"])}</p></header>
  <div class="trace-body">
    <p><strong>{safe(group_result)}</strong></p>
    <p>Offline base-checkpoint rescore of the recorded token IDs at temperature {safe(rescore["temperature"])}.
       Student {safe(rescore["student"])} &middot; Teacher {safe(rescore["teacher"])}.
       The rollout column retains the recorded generator scores.</p>
    <details><summary>Recorded completion</summary><pre class="trace-text">{safe(data["completion"])}</pre></details>
    <div class="trace-grid">
      <div class="trace-scroll"><h3>Prompt group</h3>
      <table><thead><tr><th class="trace-left">Rollout</th><th>Reward</th><th>Reward adv.</th></tr></thead>
      <tbody>{reward_rows}</tbody></table></div>
      <div class="trace-scroll"><h3>Sampled tokens</h3>
      <table><thead><tr><th class="trace-left">Row</th><th class="trace-left">Token</th>
      <th>Rollout log p</th><th>Student log p</th><th>Teacher log p</th><th>Teacher adv.</th>
      </tr></thead><tbody>{token_rows}</tbody></table>
      <small>Teacher advantage = teacher log p minus student log p (KL coefficient 1).
        Showing {len(rows)} of {len(data["tokens"])} usable tokens, including the extremes.
        {safe(data["omitted_token_count"])} token(s) excluded for nonfinite scores.</small></div>
    </div>
  </div>
</section>
"""


def display_trace(path):
    """Show the rescore and return the exact visible rows for the exercise."""
    from IPython.display import HTML, display

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    display(HTML(_trace_html(data)))
    return _display_rows(data["tokens"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--group-size", default=8, type=int)
    args = parser.parse_args()
    try:
        trace = make_trace(args.rollouts, args.models, group_size=args.group_size)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(trace, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except (TypeError, ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"Trace unavailable: {error}\n")
    print(f"Wrote token trace for group {trace['group_id']} to {args.output}")


if __name__ == "__main__":
    main()
