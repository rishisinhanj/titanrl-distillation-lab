"""Notebook facade. Keep GPU models and the TitanRL workers out of the kernel."""

import json
import os
import tempfile
import time
from html import escape
from pathlib import Path

from IPython.display import HTML, display

from lab.runner import (
    ARMS,
    RUN_DEFAULTS,
    confirmed_crossing,
    export_path,
    read_rows,
    run_arm,
    run_process,
)
from lab.tasks import TASKS
from lab.trace import display_trace
from lab.visuals import display_round


class Workshop:
    def __init__(self, task="keypad", seed=42, *, steps=None):
        if task not in TASKS:
            raise ValueError(f"Choose a task from {TASKS}.")
        self.task = task
        self.models = Path(os.getenv("LAB_MODELS", "models")).expanduser().resolve()
        runs = Path(os.getenv("LAB_RUNS", "runs")).expanduser().resolve()
        runs.mkdir(exist_ok=True, parents=True)
        self.root = Path(tempfile.mkdtemp(prefix=f"{task}-{seed}-", dir=runs))
        self.config = {
            **RUN_DEFAULTS,
            "LAB_TASK": task,
            "LAB_SEED": seed,
            "LAB_SPLIT": "test",
            "LAB_MODELS": str(self.models),
            "LAB_RUNS": str(runs),
            "LAB_EXPORT": 1,
        }
        if task in ("vault", "cipher"):
            self.config["LAB_MAX_TOKENS"] = 64
        if steps is not None:
            self.config["LAB_STEPS"] = steps
        self.rows = {}
        self.ready = False
        self.started = time.monotonic()

    def preflight(self):
        status = self.root / "environment.json"
        if not self.ready:
            print(
                "Checking the ROCm stack, both tokenizers and the two training recipes…",
                flush=True,
            )
            env = {**os.environ, **{k: str(v) for k, v in self.config.items()}}
            run_process(
                ["lab.check", status], self.root / "preflight.log", env=env, timeout=110
            )
            self.ready = True
        info = json.loads(status.read_text())
        print(
            f"{info['visible']} × {info['gpu']} available · HIP {info['hip']} · torch {info['torch']}"
        )
        print(
            f"Ready for two independent {self.config['LAB_STEPS']}-step runs. Artifacts in {self.root}"
        )

    def _require_ready(self):
        if not self.ready:
            raise RuntimeError("Run the preflight cell first.")

    def _predict(self, puzzle, models):
        self._require_ready()
        if puzzle["task"] != self.task:
            raise ValueError(
                "Re-run the settings and setup cells after switching games."
            )
        folder = Path(tempfile.mkdtemp(prefix="play-", dir=self.root))
        request = folder / "prompt.json"
        request.write_text(json.dumps([puzzle]))
        for n, (title, checkpoint) in enumerate(models):
            response = folder / f"attempt-{n}.jsonl"
            print(f"{title} is solving the puzzle…", flush=True)
            run_process(
                [
                    "lab.inference",
                    "--model",
                    checkpoint,
                    "--input",
                    request,
                    "--output",
                    response,
                    "--limit",
                    self.config["LAB_MAX_TOKENS"],
                ],
                folder / f"attempt-{n}.log",
                timeout=150,
            )
            (row,) = read_rows(response)
            if row["id"] != puzzle["id"]:
                raise ValueError("Preview returned a different puzzle.")
            display_round(puzzle, row["response"], label=title)

    def preview(self, puzzle):
        self._predict(
            puzzle,
            [
                ("Original student · 1.7B", self.models / "Qwen3-1.7B"),
                ("Frozen teacher · 8B", self.models / "Qwen3-8B"),
            ],
        )

    def train(self, arm):
        self._require_ready()
        if arm not in ARMS:
            raise ValueError(f"Unknown method {arm!r}")
        if arm in self.rows:
            print(f"{ARMS[arm]} has finished. Rerun setup to start a new pair.")
            return
        # Keep a failed attempt for debugging. A retry must never resume it.
        folder = self.root / arm
        if folder.exists():
            failed = self.root / f"{arm}-incomplete-{time.time_ns()}"
            folder.rename(failed)
            print(f"Preserved the previous attempt at {failed}")
        self.rows[arm] = run_arm(
            self.root, arm, self.config, on_update=lambda x: print(x, flush=True)
        )

    def compare(self):
        if set(self.rows) != set(ARMS):
            raise RuntimeError("Complete both live runs before comparing them.")
        show_comparison(
            self.rows, targets=(0.25, 0.50) if self.task in ("keypad", "prism") else ()
        )
        self._show_replay()

    def _show_replay(self):
        before = {k: v[0]["samples"] for k, v in self.rows.items()}
        after = {k: v[-1]["samples"] for k, v in self.rows.items()}
        changed = [
            i
            for i in range(len(before["grpo"]))
            if any(
                not before[arm][i]["solved"] and after[arm][i]["solved"] for arm in ARMS
            )
        ]
        if not changed:
            print("Neither model converted an initial miss into a solve on this suite.")
            return
        index = changed[0]
        display(HTML("<h4>Replay · first miss converted to a solve by either run</h4>"))
        puzzle = before["grpo"][index]["puzzle"]
        if before["grpo"][index]["response"] == before["opd"][index]["response"]:
            display_round(
                puzzle, before["grpo"][index]["response"], label="Both initial students"
            )
        else:
            for arm in ARMS:
                display_round(
                    puzzle,
                    before[arm][index]["response"],
                    label=ARMS[arm] + " · initial",
                )
        for arm in ARMS:
            display_round(
                puzzle, after[arm][index]["response"], label=ARMS[arm] + " · trained"
            )

    def explain_tokens(self):
        if "opd" not in self.rows:
            raise RuntimeError("Complete the distillation run first.")
        trace = self.root / "token-feedback.json"
        if not trace.exists():
            print(
                "Rescoring a real group of student attempts with the original models…",
                flush=True,
            )
            run_process(
                [
                    "lab.trace",
                    "--rollouts",
                    self.root / "opd" / "rollout_samples.jsonl",
                    "--models",
                    self.models,
                    "--output",
                    trace,
                    "--group-size",
                    self.config["LAB_SAMPLES"],
                ],
                self.root / "trace.log",
                timeout=180,
            )
        display_trace(trace)
        return json.loads(trace.read_text())["tokens"]

    def challenge(self, puzzle):
        if set(self.rows) != set(ARMS):
            raise RuntimeError(
                "Train both students before opening the final challenge."
            )
        self._predict(
            puzzle,
            [
                (label, export_path(self.root / arm, self.config["LAB_STEPS"]))
                for arm, label in ARMS.items()
            ],
        )
        print(
            f"Session elapsed: {(time.monotonic() - self.started) / 60:.1f} min, including pauses."
        )


def show_comparison(rows, targets=()):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    colors = {"grpo": "#8042b6", "opd": "#007c77"}
    with plt.rc_context(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    ):
        fig, axes = plt.subplots(
            1, 2, figsize=(10.5, 3.8), layout="constrained", sharey=True
        )
        for ax, metric, xlabel in zip(
            axes,
            ("step", "elapsed_s"),
            ("Optimizer steps", "Minutes since launch"),
            strict=True,
        ):
            for arm, label in ARMS.items():
                x = [
                    r[metric] / (60 if metric == "elapsed_s" else 1) for r in rows[arm]
                ]
                y = [r["solve_rate"] for r in rows[arm]]
                ax.plot(x, y, marker="o", lw=2.4, ms=5, color=colors[arm], label=label)
            for target in targets:
                ax.axhline(target, ls="--", lw=1, color="#566477")
            ax.set_ylim(0, 1.03)
            ax.set_xlim(left=0)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.grid(axis="y", color="#dae1e7", linewidth=0.7)
            ax.set_xlabel(xlabel)
        axes[0].set_ylabel("Exact solve rate")
        axes[0].legend(frameon=False)
        fig.suptitle(
            "Same puzzles, two ways to measure learning", fontweight="bold", size=14
        )
        display(fig)
        plt.close(fig)
    for target in targets:
        print(f"Time to {target:.0%} exact solves, confirmed at two consecutive checks")
        for arm, label in ARMS.items():
            crossing = confirmed_crossing(rows[arm], target)
            message = (
                f"{crossing['elapsed_s'] / 60:.2f} min at step {crossing['step']}"
                if crossing
                else "not confirmed within this run"
            )
            print(f"{label} · {message}")
    table = []
    for arm, label in ARMS.items():
        start, end = rows[arm][0], rows[arm][-1]
        table.append(
            f"<tr><th>{escape(label)}</th><td>{start['solved']}/{start['puzzles']}</td>"
            f"<td>{end['solved']}/{end['puzzles']}</td>"
            f"<td>{100 * (end['solve_rate'] - start['solve_rate']):+.1f} pp</td>"
            f"<td>{end['elapsed_s'] / 60:.2f} min</td></tr>"
        )
    display(
        HTML(
            "<table><thead><tr><th>Live run</th><th>Before</th><th>After</th>"
            "<th>Change</th><th>Through final evaluation</th></tr></thead><tbody>"
            + "".join(table)
            + "</tbody></table>"
            "<p>Time runs from process launch through each evaluation. Export finalization and shutdown follow the last point. A single run can be noisy. "
            "The change is in percentage points (pp).</p>"
        )
    )
