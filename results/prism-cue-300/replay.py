"""Render a compact replay as native notebook images, entirely from saved data."""

import json
from io import BytesIO
from math import exp
from pathlib import Path
from statistics import mean

from IPython.display import Image, display
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
RUN = json.loads((HERE / "workshop-1.json").read_text(encoding="utf-8"))
WIDTH = 880
INK, MUTED, DARK, RULE = "#f5f8ff", "#becfe5", "#101827", "#354763"
PURPLE, MINT, CORAL = "#c4a5ff", "#63e2cb", "#ff9a9e"


def board(pin=""):
    """Show the exact README board and optionally check a five-character guess."""
    display(
        Image(
            filename=str(HERE.parents[1] / "docs/prism-lock.png"),
            width=WIDTH,
            alt=(
                "Black and green have 8 and 2, red and pink have 5 and 7, "
                "pink and orange have 9 and 7, orange and black have 9 and 2, "
                "green and red have 8 and 5. Read orange, pink, black, red, green."
            ),
        )
    )
    if pin == "":
        return
    if not (isinstance(pin, str) and len(pin) == 5 and pin.isascii() and pin.isdigit()):
        print("Use five digits without spaces. Keep the quotes.")
        return
    guesses = RUN["play"][f"prism-play-{RUN['seed']}-0"]
    answer = next(g["response"] for g in guesses if g["solved"])
    hits = [a == b for a, b in zip(pin, answer, strict=True)]
    if all(hits):
        print(
            f"Unlocked! Your PIN {pin} beat the original student’s {guesses[0]['response']}."
        )
    else:
        print(f"{sum(hits)}/5 correct. Keep the digits shown and retry the blanks.")
        print(" ".join(d if hit else "_" for d, hit in zip(pin, hits, strict=True)))


def _panel(height):
    """Lay out in pixels, render at double resolution for high-density displays."""
    fig = Figure(figsize=(WIDTH / 100, height / 100), dpi=200, facecolor=DARK)
    canvas = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(height, 0))
    canvas.set_axis_off()
    return fig, canvas


def _text(ax, x, y, message, size=14, color=INK, bold=False, align="left"):
    ax.text(
        x,
        y,
        message,
        ha=align,
        va="center",
        color=color,
        fontsize=size * 0.72,
        weight="bold" if bold else "normal",
        family="DejaVu Sans",
    )


def _show(fig, description):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=200)
    display(Image(data=buf.getvalue(), width=WIDTH, alt=description))


def _percent(logp):
    value = exp(logp) * 100
    if value < 0.1:
        return "<0.1%"
    return f"{value:.1f}%"


def feedback():
    """Show only the five PIN digits, leaving out the end-of-turn token."""
    trace = RUN["illustrative_rescore"]
    tokens = trace["tokens"][: len(trace["completion"])]
    if "".join(t["text"] for t in tokens) != trace["completion"]:
        raise ValueError("This replay expects one token per PIN digit.")
    fig, ax = _panel(254)
    _text(ax, 24, 29, "How the teacher scored each digit", 20, bold=True)
    _text(ax, 854, 29, "Sampled PIN   " + trace["completion"], 15, MUTED, True, "right")
    for label, y in [
        ("Chosen digit", 89),
        ("Student", 137),
        ("Teacher", 166),
        ("Signal", 211),
    ]:
        _text(ax, 24, y, label, 15, MUTED, True)
    for i, t in enumerate(tokens):
        x = 222 + i * 140
        delta = t["teacher_advantage"]
        accent = MINT if delta > 0 else CORAL
        ax.add_patch(
            FancyBboxPatch(
                (x - 64, 60),
                128,
                174,
                boxstyle="round,pad=0,rounding_size=10",
                facecolor="#19283f",
                edgecolor=RULE,
                linewidth=0.8,
            )
        )
        _text(ax, x, 89, t["text"], 26, INK, True, "center")
        _text(ax, x, 137, _percent(t["student_logprob"]), 16, PURPLE, True, "center")
        _text(ax, x, 166, _percent(t["teacher_logprob"]), 16, MINT, True, "center")
        ax.plot([x - 49, x + 49], [187, 187], color=RULE, lw=0.9)
        _text(ax, x, 211, f"{delta:+.2f}".replace("-", "−"), 17, accent, True, "center")
    _show(
        fig,
        "Sampled PIN 20384. The teacher favors the third digit and strongly discourages the fourth.",
    )


def _solves_at_step_60():
    """Use all three paired Race benchmarks, independent of the workshop trace."""
    counts = {"opd": [], "grpo": []}
    for seed in (42, 43, 44):
        pair = json.loads((HERE / f"seed-{seed}.json").read_text(encoding="utf-8"))
        for arm, solves in counts.items():
            rows = pair["arms"][arm]["validation"]
            (row,) = (r for r in rows if r["step"] == 60)
            if row["puzzles"] != 128 or row["solve_mask"].count("1") != row["solved"]:
                raise ValueError(f"Invalid evaluation for {arm}, seed {seed}")
            solves.append(row["solved"])
    return counts


def race():
    """Compare exact solves at the first confirmed distillation milestone."""
    counts = _solves_at_step_60()
    fig, ax = _panel(255)
    _text(ax, 24, 32, "Locks solved after 60 training updates", 21, bold=True)
    _text(ax, 854, 32, "AMD Instinct MI355X", 14, MUTED, True, "right")
    ax.plot([24, 856], [62, 62], color=RULE, lw=0.8)
    _text(ax, 24, 90, "Mean solve rate", 15, MUTED, True)
    for x, value in ((151, "0%"), (319, "50%"), (487, "100%")):
        _text(ax, x, 122, value, 13, MUTED, False, "center")
    _text(ax, 729, 90, "Locks opened out of 128", 15, MUTED, True, "center")
    ax.plot([597, 597], [84, 230], color=RULE, lw=0.8)
    for i, seed in enumerate((42, 43, 44)):
        _text(ax, 644 + 85 * i, 122, f"Seed {seed}", 13, MUTED, False, "center")

    for arm, label, color, y in (
        ("opd", "Distillation", MINT, 161),
        ("grpo", "GRPO", PURPLE, 211),
    ):
        rate = mean(counts[arm]) / 128
        _text(ax, 24, y, label, 17, color, True)
        ax.barh(y, 336, height=20, left=151, color="#293b55")
        ax.barh(y, 336 * rate, height=20, left=151, color=color)
        _text(ax, 571, y, f"{rate:.1%}", 21, color, True, "right")
        for i, solved in enumerate(counts[arm]):
            _text(ax, 644 + 85 * i, y, str(solved), 19, color, True, "center")
    _show(
        fig,
        f"After 60 updates, distillation solved {mean(counts['opd']) / 128:.1%} of locks "
        f"and GRPO solved {mean(counts['grpo']) / 128:.1%}. "
        f"Solves out of 128 by seed: {counts['opd']} versus {counts['grpo']}.",
    )
