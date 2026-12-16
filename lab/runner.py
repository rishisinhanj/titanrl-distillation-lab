"""Launch a fresh TitanRL process and validate the evidence before showing results."""

import itertools
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

from lab.tasks import evaluation_seed, make_puzzle, score

ARMS = {"grpo": "GRPO", "opd": "Distillation"}
RUN_DEFAULTS = {
    "LAB_PROMPTS": 4,
    "LAB_SAMPLES": 8,
    "LAB_EVAL_EVERY": 20,
    "LAB_EVAL_N": 128,
    "LAB_LR": 3e-6,
    "LAB_MAX_TOKENS": 16,
    "LAB_STEPS": 100,
    "LAB_FILTER_ZERO": 0,
}
ROOT = Path(__file__).resolve().parents[1]


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate_run(folder, config):
    """Every reported point must contain the complete suite from the expected policy."""
    rows = read_rows(folder / "validation.jsonl")
    n = int(config["LAB_EVAL_N"])
    steps, freq = int(config["LAB_STEPS"]), int(config["LAB_EVAL_EVERY"])
    split = config["LAB_SPLIT"]
    eval_seed = evaluation_seed(config["LAB_TASK"], split, int(config["LAB_SEED"]))
    if config.get("evaluation_seed", eval_seed) != eval_seed:
        raise ValueError(
            "Evaluation seed differs from this recipe. Check the workshop version."
        )
    puzzles = [make_puzzle(config["LAB_TASK"], split, i, eval_seed) for i in range(n)]
    expected = [*range(0, steps, freq), steps]
    if [row["step"] for row in rows] != expected:
        raise ValueError(
            f"Incomplete evaluation schedule in {folder}. Expected {expected}"
        )
    previous = -1
    for row in rows:
        step = row["step"]
        if not (row["policy_version"] == step and row["elapsed_s"] > previous):
            raise ValueError(f"Invalid policy or elapsed time at step {step}")
        previous = row["elapsed_s"]
        if len(row["samples"]) != n or row["puzzles"] != n:
            raise ValueError("Missing evaluation samples")
        count = 0
        for puzzle, sample in zip(puzzles, row["samples"], strict=True):
            if puzzle != sample["puzzle"] or sample["puzzle_id"] != puzzle["id"]:
                raise ValueError(f"Unexpected held-out puzzle at step {step}")
            if (
                sample["min_policy_version"] != step
                or sample["max_policy_version"] != step
            ):
                raise ValueError("Mixed policy versions")
            solved = score(puzzle, sample["response"])["solved"]
            if solved != sample["solved"]:
                raise ValueError("Stored answer disagrees with task scorer")
            count += solved
        if count != row["solved"] or count / n != row["solve_rate"]:
            raise ValueError("Incorrect exact-solve total")
    return rows


def recorded_rollouts(path):
    """Count logged, non-evaluation generation. Async workers can run ahead."""
    attempts = tokens = 0
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["is_validation"]:
                continue
            attempts += 1
            for turn in row["turns"]:
                tokens += len(turn["completion_token_ids"] or [])
    return {"recorded_attempts": attempts, "recorded_output_tokens": tokens}


def run_process(args, log, *, env=None, timeout=1200, progress=None):
    """Keep actor logs out of the notebook and stop this process group on timeout."""
    start = time.monotonic()
    if log.exists():
        log = log.with_name(f"{log.stem}-{time.time_ns()}.log")
    with log.open("x", encoding="utf-8") as output:
        proc = subprocess.Popen(
            [sys.executable, "-u", "-m", *map(str, args)],
            stdout=output,
            stderr=subprocess.STDOUT,
            cwd=ROOT,
            env=env,
            start_new_session=True,
        )
        try:
            while proc.poll() is None:
                elapsed = time.monotonic() - start
                if elapsed >= timeout:
                    raise TimeoutError(f"Stopped after {timeout}s. Inspect {log}")
                if progress:
                    progress(elapsed)
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            _stop_workers(proc)
            raise
    if proc.returncode:
        _stop_workers(proc)
        with log.open("rb") as handle:
            handle.seek(max(0, log.stat().st_size - 2048))
            hint = handle.read().decode(errors="replace").strip().splitlines()[-2:]
        raise RuntimeError(
            f"{args[0]} exited with code {proc.returncode}. See {log}\n"
            + "\n".join(hint)
        )
    return time.monotonic() - start


def _stop_workers(proc):
    # Every launch starts its own session. Check the entire group even if its
    # leader has already exited, since Monarch starts separate worker processes.
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
        for _ in range(40):
            proc.poll()
            os.killpg(proc.pid, 0)
            time.sleep(0.5)
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def confirmed_crossing(rows, target):
    """Time of the second of two consecutive qualifying observed evaluations."""
    return next(
        (
            b
            for a, b in itertools.pairwise(rows)
            if min(a["solve_rate"], b["solve_rate"]) >= target
        ),
        None,
    )


def milestone_lines(rows, target):
    """Show observed completion times only and suppress comparisons with missing data."""
    yield f"{target:.0%} exact solves at two consecutive checks"
    elapsed = {}
    start_met = False
    for arm, label in ARMS.items():
        series = rows[arm]
        crossing = confirmed_crossing(series, target)
        if series[0]["solve_rate"] >= target:
            start_met = True
            yield f"{label} · already at target before training"
        elif crossing is None:
            last = series[-1]
            yield f"{label} · unconfirmed after {last['step']} updates ({last['elapsed_s'] / 60:.2f} min)"
        else:
            elapsed[arm] = crossing["elapsed_s"]
            yield f"{label} · {elapsed[arm] / 60:.2f} min at update {crossing['step']}"
    if start_met:
        yield "Skip the time comparison because a student started at the target."
    elif len(elapsed) == len(ARMS):
        gap = elapsed["grpo"] - elapsed["opd"]
        if abs(gap) < 1:
            yield "Both confirmed within one second of each other."
        else:
            first = ARMS["opd" if gap > 0 else "grpo"]
            yield f"{first} confirmed {abs(gap):.0f} seconds earlier on this run."


def run_arm(root, arm, config, on_update=print):
    """Execute one independent training arm. Never resume an earlier run."""
    label = ARMS[arm]
    folder = root / arm
    folder.mkdir(parents=True, exist_ok=False)
    manifest = {
        **config,
        "arm": arm,
        "evaluation_seed": evaluation_seed(
            config["LAB_TASK"], config["LAB_SPLIT"], int(config["LAB_SEED"])
        ),
        "LAB_LAUNCH_MONOTONIC": time.monotonic(),
        "started_epoch": time.time(),
    }
    (folder / "launch.json").write_text(json.dumps(manifest, indent=2))
    env = {
        **os.environ,
        **{k: str(v) for k, v in manifest.items() if k.startswith("LAB_")},
    }
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
    last_seen = 0
    last_message = 0

    def progress(elapsed):
        nonlocal last_seen, last_message
        path = folder / "validation.jsonl"
        if path.exists():
            try:
                events = read_rows(path)
            except json.JSONDecodeError:
                return  # A writer may still be finishing the last line.
            for event in events[last_seen:]:
                on_update(
                    f"{label} · {elapsed / 60:.1f} min · step {event['step']:>3} · "
                    f"{event['solved']}/{event['puzzles']} solved ({event['solve_rate']:.1%})"
                )
                last_message = elapsed
            last_seen = len(events)
        if elapsed - last_message > 45:
            state = "training" if last_seen else "loading models and starting workers"
            on_update(f"{label} · {elapsed / 60:.1f} min · {state}")
            last_message = elapsed

    on_update(f"{label} · starting from Qwen3-1.7B")
    duration = run_process(
        [
            "torchtitan.rl.train",
            "--module",
            "lab.recipe",
            "--config",
            arm,
            "--output-dir",
            folder,
        ],
        folder / "controller.log",
        env=env,
        timeout=1200,
        progress=progress,
    )
    progress(duration)
    rows = validate_run(folder, manifest)
    if int(config.get("LAB_EXPORT", 1)):
        exported = export_path(folder, config["LAB_STEPS"])
        if not (exported / "config.json").exists() or not any(
            exported.glob("*.safetensors")
        ):
            raise RuntimeError(f"No usable export in {exported}")
    metrics = read_rows(folder / "metrics.jsonl")
    train = [
        r["metrics"] for r in metrics if "rollout/output_tokens/mean" in r["metrics"]
    ]
    if len(train) != int(config["LAB_STEPS"]):
        raise ValueError(
            f"Expected one training metric row per update, saw {len(train)}"
        )
    summary = {
        "arm": arm,
        "wall_s": duration,
        "updates": len(train),
        "mean_policy_age": sum(m["train_batch/policy_age/mean"] for m in train)
        / len(train),
        "max_policy_age": max(m["train_batch/policy_age_max"] for m in train),
        "training_samples": int(
            sum(m["train_batch/num_training_samples"] for m in train)
        ),
        "trainable_groups": int(
            sum(m["train_batch/num_rollout_groups"] for m in train)
        ),
        "metric_only_groups": int(
            sum(m["train_batch/num_metric_only_groups"] for m in train)
        ),
        **recorded_rollouts(folder / "rollout_samples.jsonl"),
        "equal_reward_group_fraction": sum(
            m["rollout_reward/group_zero_std_frac/mean"] for m in train
        )
        / len(train),
        "validation": [
            {k: v for k, v in item.items() if k != "samples"} for item in rows
        ],
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    on_update(f"{label} · completed in {duration / 60:.1f} min")
    return rows


def export_path(folder, steps):
    return Path(folder) / "checkpoint" / "exports" / f"step-{steps}"
