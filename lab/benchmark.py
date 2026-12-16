"""Repeat the predeclared paired comparison from a prepared AMD lab environment."""

import argparse
import json
import os
import tempfile
from pathlib import Path
from time import monotonic, time

from lab.check import source_digest
from lab.runner import RUN_DEFAULTS, confirmed_crossing, run_arm
from lab.tasks import evaluation_seed, score

# Counterbalance launch order. Keep the exact same evaluation puzzles for each
# seed. These are independent training runs, not independent test datasets.
PAIRS = ((42, ("grpo", "opd")), (43, ("opd", "grpo")), (44, ("grpo", "opd")))
TARGETS = (0.25, 0.5)


def pack(rows):
    """A compact, auditable summary. Match each solve to an individual puzzle."""
    return [
        {
            "step": r["step"],
            "elapsed_s": round(r["elapsed_s"], 3),
            "solved": r["solved"],
            "valid": sum(
                int(score(p["puzzle"], p["response"])["valid"]) for p in r["samples"]
            ),
            "puzzles": r["puzzles"],
            "solve_mask": "".join(str(int(p["solved"])) for p in r["samples"]),
        }
        for r in rows
    ]


def milestones(rows):
    result = {}
    for target in TARGETS:
        started_above = rows[0]["solve_rate"] >= target
        hit = confirmed_crossing(rows, target)
        result[f"{target:.0%}"] = {
            "met_at_start": started_above,
            "confirmed_step": hit["step"] if hit is not None else None,
            "confirmed_s": round(hit["elapsed_s"], 3) if hit is not None else None,
        }
    return result


def run_pair(root, task, seed, order, config, *, deadline=None, filter_control=False):
    name = "stock" if filter_control else task
    pair = root / f"{name}-{seed}"
    pair.mkdir()
    config = {
        **config,
        "LAB_SEED": seed,
        "LAB_TASK": task,
        "LAB_SPLIT": "test",
        "LAB_EXPORT": 0,
        "LAB_FILTER_ZERO": int(filter_control),
    }
    record = {
        "task": task,
        "evaluation_seed": evaluation_seed(task, "test", seed),
        "steps": config.get("LAB_STEPS", RUN_DEFAULTS["LAB_STEPS"]),
        "seed": seed,
        "order": order,
        "filter_control": filter_control,
        "lab_sha256": source_digest(),
        "arms": {arm: {"status": "not_started"} for arm in order},
    }

    def save():
        temporary = pair / "pair.tmp"
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(pair / "pair.json")

    save()
    for arm in order:
        if deadline and time() + 1210 >= deadline:
            raise TimeoutError("Insufficient time for another full training run.")
        print(f"Starting {task}, seed {seed}, {arm}", flush=True)
        started = monotonic()
        record["arms"][arm] = {"status": "running"}
        save()
        try:
            rows = run_arm(
                pair, arm, config, on_update=lambda msg: print(msg, flush=True)
            )
            summary = json.loads((pair / arm / "summary.json").read_text())
            summary.update(
                status="complete", validation=pack(rows), milestones=milestones(rows)
            )
            record["arms"][arm] = summary
        except BaseException as exc:
            # Diagnostics and any partial evaluations remain in this arm's folder.
            record["arms"][arm] = {
                "status": "timeout"
                if isinstance(exc, TimeoutError)
                else "interrupted"
                if isinstance(exc, KeyboardInterrupt)
                else "failed",
                "error_class": type(exc).__name__,
                "wall_s": round(monotonic() - started, 3),
            }
            save()
            raise
        save()
    if len(order) == 2:
        left, right = (
            record["arms"][key]["validation"][0]["solve_mask"] for key in order
        )
        record["initial_solve_disagreements"] = sum(
            a != b for a, b in zip(left, right, strict=True)
        )
        save()
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--steps",
        type=int,
        choices=(100, 300),
        default=100,
        help="Choose a full training horizon. Both recipes decay linearly to their own horizon.",
    )
    cli.add_argument("--task", choices=["keypad", "prism"], default="prism")
    cli.add_argument(
        "--seeds", type=int, nargs="+", choices=[42, 43, 44], default=[42, 43, 44]
    )
    cli.add_argument(
        "--filter-control",
        action="store_true",
        help="Run the stock zero-variance filter on reward-only GRPO instead of the paired study.",
    )
    cli.add_argument(
        "--deadline",
        type=float,
        help="Optional Unix timestamp. Stop before a new run could exceed it.",
    )
    args = cli.parse_args()
    out = Path(os.getenv("LAB_RUNS", "runs")).expanduser().resolve()
    out.mkdir(exist_ok=True, parents=True)
    root = Path(tempfile.mkdtemp(prefix="benchmark-", dir=out))
    print(f"Results in {root}", flush=True)
    config = {
        **RUN_DEFAULTS,
        "LAB_STEPS": args.steps,
        "LAB_MODELS": str(Path(os.getenv("LAB_MODELS", "models")).resolve()),
        "LAB_RUNS": str(out),
    }
    (root / "plan.json").write_text(
        json.dumps(
            {
                "task": args.task,
                "steps": args.steps,
                "seeds": args.seeds,
                "filter_control": args.filter_control,
            },
            indent=2,
        )
        + "\n"
    )
    for seed, order in PAIRS:
        if seed not in args.seeds:
            continue
        run_pair(
            root,
            args.task,
            seed,
            ("grpo",) if args.filter_control else order,
            config,
            deadline=args.deadline,
            filter_control=args.filter_control,
        )


if __name__ == "__main__":
    main()
