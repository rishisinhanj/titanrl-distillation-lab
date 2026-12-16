"""Audit paired TitanRL JSON and regenerate the figure without a GPU."""

import argparse
import itertools
import json
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
LABELS = {"grpo": "GRPO", "opd": "Distillation"}
COLORS = {"grpo": "#773bad", "opd": "#00776b"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def crossing(rows, count):
    for first, second in itertools.pairwise(rows):
        if min(first["solved"], second["solved"]) >= count:
            return second
    return None


def audit(pair):
    seed = pair["seed"]
    steps = pair.get("steps", 100)
    require(steps in (100, 300), "Unexpected horizon")
    filtered = pair["filter_control"]
    expected = (
        ["grpo"] if filtered else (["opd", "grpo"] if seed == 43 else ["grpo", "opd"])
    )
    require(pair["order"] == expected, f"Unexpected launch order for seed {seed}")
    require(set(pair["arms"]) == set(expected), "Missing or unexpected arm")
    masks = []
    for arm in expected:
        run = pair["arms"][arm]
        require(run["status"] == "complete", f"Trial incomplete for {arm} seed {seed}")
        require(
            run["updates"] == steps and run["trainable_groups"] == 4 * steps,
            "Check the training budget",
        )
        rows = run["validation"]
        require(
            [r["step"] for r in rows] == list(range(0, steps + 1, 20)),
            "Missing evaluation",
        )
        masks.append(rows[0]["solve_mask"])
        previous = 0
        for row in rows:
            if "evaluation_seed" in pair:
                require(
                    row["solved"] <= row["valid"] <= row["puzzles"],
                    "Invalid count of well-formed answers",
                )
            mask = row["solve_mask"]
            require(
                row["puzzles"] == len(mask) == 128 and set(mask) <= {"0", "1"},
                "Invalid mask",
            )
            require(
                mask.count("1") == row["solved"], "Solve total disagrees with the mask"
            )
            require(
                previous < row["elapsed_s"] <= run["wall_s"] + 0.001,
                "Invalid evaluation time",
            )
            previous = row["elapsed_s"]
        for threshold in (32, 64):
            observed = crossing(rows, threshold)
            saved = run["milestones"][f"{threshold / 128:.0%}"]
            require(
                saved["met_at_start"] == (rows[0]["solved"] >= threshold),
                "Bad baseline flag",
            )
            for key, field in (
                ("confirmed_step", "step"),
                ("confirmed_s", "elapsed_s"),
            ):
                require(
                    saved[key] == (observed[field] if observed else None),
                    f"Invalid {key}",
                )
    if not filtered:
        different = sum(a != b for a, b in zip(*masks, strict=True))
        require(
            different == pair["initial_solve_disagreements"],
            "Incorrect baseline comparison",
        )


def describe(pairs):
    for pair in pairs:
        audit(pair)
        for arm in pair["order"]:
            run = pair["arms"][arm]
            curve = [r["solved"] for r in run["validation"]]
            times = []
            for mark in ("25%", "50%"):
                point = run["milestones"][mark]
                value = point["confirmed_s"]
                times.append(
                    "at start"
                    if point["met_at_start"]
                    else f"{value:.1f}s"
                    if value
                    else "unconfirmed"
                )
            print(pair["seed"], LABELS[arm], curve, "25% / 50%", *times)
    for arm, name in LABELS.items():
        runs = [p["arms"][arm] for p in pairs]
        print(
            name,
            f"mean final {mean(r['validation'][-1]['solved'] / 128 for r in runs):.1%}",
        )
    for mark in ("25%", "50%"):
        deltas = [paired_delta(pair, mark) for pair in pairs]
        for pair, delta in zip(pairs, deltas, strict=True):
            print(
                pair["seed"],
                mark,
                "GRPO minus distillation",
                f"{delta:+.1f}s" if delta is not None else "no paired time",
            )
        if None not in deltas:
            print(mark, f"median paired difference {median(deltas):+.1f}s")
        else:
            print(
                mark,
                f"{len(pairs) - deltas.count(None)}/{len(pairs)} comparable pairs. No all-seed speed estimate.",
            )


def paired_delta(pair, mark):
    """Return positive seconds when distillation is faster. Require two observed times."""
    grpo, opd = (pair["arms"][arm]["milestones"][mark] for arm in ("grpo", "opd"))
    if any(p["met_at_start"] or p["confirmed_s"] is None for p in (grpo, opd)):
        return None
    return grpo["confirmed_s"] - opd["confirmed_s"]


def load_pairs(folder):
    """Read either the original benchmark tree or this repository's compact copy."""
    pairs = []
    for seed in (42, 43, 44):
        files = [
            path
            for path in (
                folder / f"seed-{seed}.json",
                folder / f"keypad-{seed}/pair.json",
                folder / f"prism-{seed}/pair.json",
            )
            if path.is_file()
        ]
        if not files:
            print(f"Seed {seed} has no recorded run")
            continue
        require(len(files) == 1, f"Ambiguous records for seed {seed}")
        pair = json.loads(files[0].read_text())
        require(
            not pair["filter_control"] and pair["seed"] == seed,
            f"Unexpected record for seed {seed}",
        )
        print(seed, {arm: r["status"] for arm, r in pair["arms"].items()})
        pairs.append(pair)
    require(len(pairs) == 3, "The three-seed comparison is incomplete")
    require(len({p["task"] for p in pairs}) == 1, "Mixed games")
    require(
        len({p.get("evaluation_seed", 42) for p in pairs}) == 1, "Mixed test suites"
    )
    require(len({p.get("steps", 100) for p in pairs}) == 1, "Mixed training horizons")
    require(len({p["lab_sha256"] for p in pairs}) == 1, "Mixed workshop builds")
    return pairs


def plot(pairs, path, title):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": "#17243c",
            "axes.labelcolor": "#374962",
            "xtick.color": "#43566f",
            "ytick.color": "#43566f",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), sharey=True)
    fig.subplots_adjust(top=0.75, left=0.075, right=0.97, bottom=0.20, wspace=0.12)
    fig.text(
        0.05,
        0.91,
        f"{title}  /  Exact solves on 128 held-out puzzles",
        size=16,
        weight="bold",
    )
    fig.text(
        0.05,
        0.845,
        "Three training seeds   ·   Qwen3-1.7B student   ·   Qwen3-8B teacher   ·   AMD Instinct MI355X",
        color="#43566f",
    )
    for axis, key, label in zip(
        axes,
        ("step", "elapsed_s"),
        ("Optimizer updates", "Minutes from launch"),
        strict=True,
    ):
        for arm, legend in LABELS.items():
            series = [pair["arms"][arm]["validation"] for pair in pairs]
            for rows in series:
                x = [r[key] / (60 if key == "elapsed_s" else 1) for r in rows]
                y = [r["solved"] / 128 for r in rows]
                axis.plot(x, y, color=COLORS[arm], lw=1.3, alpha=0.25)
            points = list(zip(*series, strict=True))
            x = [
                mean(r[key] for r in group) / (60 if key == "elapsed_s" else 1)
                for group in points
            ]
            y = [mean(r["solved"] / 128 for r in group) for group in points]
            axis.plot(
                x,
                y,
                color=COLORS[arm],
                lw=2.7,
                label=legend,
                marker="o" if arm == "opd" else "s",
                markersize=6,
                markeredgewidth=0.7,
                markeredgecolor="white",
            )
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e0e6ee", linewidth=0.9)
        for threshold in (0.25, 0.50):
            axis.axhline(threshold, ls=(0, (3, 4)), lw=1, color="#8194ab", zorder=0.8)
        axis.set_ylim(-0.025, 1.04)
        axis.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        axis.set_xlabel(label, labelpad=8)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=6)
        if key == "elapsed_s":
            axis.set_xlim(left=0)
    axes[1].legend(loc="upper left", frameon=False)
    fig.text(
        0.05,
        0.043,
        "Bold points average the three runs at each checkpoint. Thin lines show individual seeds. Time includes startup and evaluation.",
        size=9.2,
        color="#43566f",
    )
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def describe_control(path, pair):
    """Keep filtered GRPO outside the paired estimate, including interrupted runs."""
    stock = json.loads(path.read_text())
    seed = pair["seed"]
    require(
        stock["filter_control"]
        and stock["order"] == ["grpo"]
        and set(stock["arms"]) == {"grpo"}
        and stock["seed"] == seed
        and stock["task"] == pair["task"]
        and stock.get("evaluation_seed", 42) == pair.get("evaluation_seed", 42)
        and stock.get("steps", 100) == pair.get("steps", 100)
        and stock["lab_sha256"] == pair["lab_sha256"],
        "Unexpected control",
    )
    record = stock["arms"]["grpo"]
    if record["status"] == "complete":
        audit(stock)
        rows = record["validation"]
        print(seed, "Filtered GRPO complete", [row["solved"] for row in rows])
    else:
        rows = record["completed_evaluations"]
        logged = record["optimizer_updates_logged"]
        require(
            record["status"] == "failed"
            and 0 <= logged < stock.get("steps", 100)
            and rows
            and rows[-1]["step"] <= logged
            and [r["step"] for r in rows] == list(range(0, rows[-1]["step"] + 1, 20)),
            "Unexpected incomplete control",
        )
        for row in rows:
            mask = row["solve_mask"]
            require(
                row["puzzles"] == len(mask) == 128
                and set(mask) <= {"0", "1"}
                and mask.count("1") == row["solved"],
                "Invalid partial control mask",
            )
        print(
            seed,
            f"Filtered GRPO stopped after {logged} logged updates, no final result.",
            record["reason"],
        )
    for threshold in (32, 64):
        observed = crossing(rows, threshold)
        if observed and rows[0]["solved"] < threshold:
            print(
                f"  {threshold}/128 confirmed at {observed['elapsed_s']:.1f}s (step {observed['step']})"
            )
        else:
            print(f"  {threshold}/128 has no comparable time")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=HERE / "prism-cue-300")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    pairs = load_pairs(args.folder)
    describe(pairs)
    for filename in ("filter-control.json", "filter-incomplete.json"):
        path = args.folder / filename
        if path.exists():
            describe_control(path, pairs[0])
    filtered = args.folder / "filtered"
    if filtered.is_dir():
        for pair in pairs:
            describe_control(filtered / f"seed-{pair['seed']}.json", pair)
    if args.plot:
        title = {"keypad": "Vault Code", "prism": "Prism Lock"}[pairs[0]["task"]]
        plot(pairs, args.folder / "comparison.png", title)


if __name__ == "__main__":
    main()
