"""Repeat the predeclared paired comparison from a prepared AMD lab environment."""

import argparse
import json
import os
import tempfile
from pathlib import Path
from time import time

from lab.runner import RUN_DEFAULTS, confirmed_crossing, run_arm

# Counterbalance launch order. Keep the exact same evaluation puzzles for each
# seed. These are independent training runs, not independent test datasets.
PAIRS = ((42, ("grpo", "opd")), (43, ("opd", "grpo")), (44, ("grpo", "opd")))
TARGET = 0.25


def pack(rows):
    """A compact, auditable summary. Match each solve to an individual puzzle."""
    return [
        {
            "step": r["step"],
            "elapsed_s": round(r["elapsed_s"], 3),
            "solved": r["solved"],
            "puzzles": r["puzzles"],
            "solve_mask": "".join(str(int(p["solved"])) for p in r["samples"]),
        }
        for r in rows
    ]


def run_pair(root, task, seed, order, config, *, deadline=None):
    pair = root / f"{task}-{seed}"
    pair.mkdir()
    config = {
        **config,
        "LAB_SEED": seed,
        "LAB_TASK": task,
        "LAB_SPLIT": "test",
        "LAB_EXPORT": 0,
        "LAB_FILTER_ZERO": 0,
    }
    record = {"task": task, "seed": seed, "order": order, "arms": {}}
    for arm in order:
        if deadline and time() + 1210 >= deadline:
            raise TimeoutError("Insufficient time for another full training run.")
        print(f"Starting {task}, seed {seed}, {arm}", flush=True)
        rows = run_arm(pair, arm, config, on_update=lambda msg: print(msg, flush=True))
        summary = json.loads((pair / arm / "summary.json").read_text())
        summary["validation"] = pack(rows)
        hit = confirmed_crossing(rows, TARGET)
        summary["confirmed_step"] = hit["step"] if hit is not None else None
        summary["confirmed_s"] = round(hit["elapsed_s"], 3) if hit is not None else None
        record["arms"][arm] = summary
        (pair / "pair.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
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
        "LAB_MODELS": str(Path(os.getenv("LAB_MODELS", "models")).resolve()),
        "LAB_RUNS": str(out),
    }
    for seed, order in PAIRS:
        if seed not in args.seeds:
            continue
        if args.filter_control:
            if args.deadline and time() + 1210 >= args.deadline:
                raise TimeoutError("Insufficient time for another training run.")
            folder = root / f"stock-{seed}"
            run_arm(
                folder,
                "grpo",
                {
                    **config,
                    "LAB_SEED": seed,
                    "LAB_TASK": "keypad",
                    "LAB_SPLIT": "test",
                    "LAB_EXPORT": 0,
                    "LAB_FILTER_ZERO": 1,
                },
            )
        else:
            run_pair(root, "keypad", seed, order, config, deadline=args.deadline)


if __name__ == "__main__":
    main()
