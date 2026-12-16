"""Reproduce or audit the preregistered Prism Lock format-cue development gate."""

import argparse
import json
import os
import tempfile
from collections import Counter
from itertools import pairwise
from pathlib import Path

from lab.benchmark import PAIRS, milestones, pack
from lab.check import source_digest
from lab.runner import RUN_DEFAULTS, run_arm
from lab.tasks import evaluation_seed, score
from results.report import crossing, require

PLAN = (*PAIRS, (42, ("opd", "grpo")))
CHECK_STEPS = tuple(range(0, 101, 20))
DEV_SEED = 42
PUZZLES = 128
ARCHIVE = Path(__file__).resolve().parent / "prism-cue" / "dev"


def audit(records):
    """Recompute the gate from compact, ordered development records."""
    require(len(records) == len(PLAN), "Expected four development pairs")
    require(
        len({record["lab_sha256"] for record in records}) == 1,
        "Mixed workshop builds",
    )
    failures = []
    confirmed = 0
    for index, (record, (seed, order)) in enumerate(zip(records, PLAN), 1):
        require(
            (record["task"], record["split"], record["evaluation_seed"])
            == ("prism", "dev", DEV_SEED),
            f"Pair {index} uses the wrong development suite",
        )
        require(
            record["seed"] == seed and tuple(record["order"]) == order,
            f"Pair {index} has the wrong seed or launch order",
        )
        arms = record["arms"]
        require(not set(arms).difference(order), f"Unexpected arm in pair {index}")
        for arm in order:
            label = f"Pair {index} seed {seed} {arm}"
            run = arms.get(arm, {})
            status = run.get("status", "missing")
            if status != "complete":
                failures.append(f"{label}: {status}")
                continue
            require(run["updates"] == CHECK_STEPS[-1], f"{label}: wrong update count")
            checks = run["validation"]
            require(
                tuple(row["step"] for row in checks) == CHECK_STEPS,
                f"{label}: wrong evaluation schedule",
            )
            for row in checks:
                mask = row["solve_mask"]
                require(
                    row["puzzles"] == len(mask) == PUZZLES
                    and set(mask) <= {"0", "1"}
                    and mask.count("1") == row["solved"]
                    and row["solved"] <= row["valid"] <= PUZZLES,
                    f"{label}: invalid counts at step {row['step']}",
                )
            valid = [row["valid"] for row in checks]
            if any(max(left, right) < PUZZLES // 2 for left, right in pairwise(valid)):
                failures.append(f"{label}: sustained format failure")
            if valid[-1] < 116:
                failures.append(f"{label}: only {valid[-1]}/{PUZZLES} valid at the end")
            if arm == "opd" and crossing(checks, PUZZLES // 4) is not None:
                confirmed += 1
    if confirmed < 3:
        failures.append("Distillation must confirm 25% in at least three of four runs")
    return confirmed, failures


def _save(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run():
    """Run four fresh pairs on the prepared host. Preserve partial runs on failure."""
    for seed, _ in PLAN:
        require(
            evaluation_seed("prism", "dev", seed) == DEV_SEED,
            "The launch recipe must use Prism development seed 42",
        )
    models = Path(os.getenv("LAB_MODELS", "models")).resolve()
    runs = Path(os.getenv("LAB_RUNS", "runs")).resolve()
    runs.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="dev-cue-", dir=runs))
    print(f"Development results in {root}", flush=True)

    build = source_digest()
    for index, (seed, order) in enumerate(PLAN, 1):
        pair = root / f"pair-{index}"
        pair.mkdir()
        path = pair / "dev.json"
        config = {
            **RUN_DEFAULTS,
            "LAB_MODELS": str(models),
            "LAB_RUNS": str(runs),
            "LAB_TASK": "prism",
            "LAB_SPLIT": "dev",
            "LAB_SEED": seed,
            "LAB_STEPS": CHECK_STEPS[-1],
            "LAB_EXPORT": 0,
        }
        record = {
            "task": "prism",
            "split": "dev",
            "evaluation_seed": DEV_SEED,
            "seed": seed,
            "order": order,
            "lab_sha256": build,
            "arms": {arm: {"status": "not_started"} for arm in order},
        }
        _save(path, record)
        for arm in order:
            print(f"Pair {index}, seed {seed}, {arm}", flush=True)
            record["arms"][arm] = {"status": "running"}
            _save(path, record)
            try:
                rows = run_arm(pair, arm, config)
                summary = json.loads(
                    (pair / arm / "summary.json").read_text(encoding="utf-8")
                )
                checks = pack(rows)
                for check, row in zip(checks, rows, strict=True):
                    invalid = Counter(
                        sample["response"][:60]
                        for sample in row["samples"]
                        if not score(sample["puzzle"], sample["response"])["valid"]
                    )
                    check["most_common_invalid_prefix"] = invalid.most_common(1)
                record["arms"][arm] = {
                    **summary,
                    "status": "complete",
                    "validation": checks,
                    "milestones": milestones(rows),
                }
            except BaseException as error:
                record["arms"][arm] = {
                    "status": "interrupted"
                    if isinstance(error, KeyboardInterrupt)
                    else "failed",
                    "error": str(error),
                }
                _save(path, record)
                raise
            _save(path, record)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Train on the prepared host")
    parser.add_argument(
        "--folder", type=Path, help=f"Audit directory (default: {ARCHIVE})"
    )
    args = parser.parse_args()
    if args.run and args.folder:
        parser.error("--folder is only for auditing a previous run")
    root = run() if args.run else args.folder or ARCHIVE
    try:
        records = [
            json.loads(
                (root / f"pair-{index}" / "dev.json").read_text(encoding="utf-8")
            )
            for index in range(1, len(PLAN) + 1)
        ]
        confirmed, failures = audit(records)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"Cannot audit the development gate in {root}: {error}\n")
    print(f"Distillation confirmed 25% in {confirmed}/{len(PLAN)} dev runs")
    for failure in failures:
        print(failure)
    print("Development gate failed." if failures else "Development gate passed.")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
