"""An optional, read-only check of how a single separator rule affects grading."""

import json
import re
from pathlib import Path

from lab.runner import ARMS
from lab.tasks import make_puzzle, score

ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "prism-cue" / "answers.json"


def archived_samples(data, seed, arm, step):
    responses = data["responses"][str(seed)][arm][str(step)]
    return [
        {
            "puzzle": make_puzzle("prism", "test", index, data["evaluation_seed"]),
            "response": response,
        }
        for index, response in enumerate(responses)
    ]


def check_spacing(samples):
    """Regrade a copy of each PIN. Leave prose, tabs and other formats alone."""
    checks = []
    for item in samples:
        puzzle, raw = item["puzzle"], item["response"]
        if puzzle["task"] != "prism":
            raise ValueError("The separator exercise is for Prism Lock only.")
        spaced = re.fullmatch(r"[0-9](?: [0-9]){4}", raw.strip()) is not None
        compact = raw.strip().replace(" ", "") if spaced else raw
        checks.append(
            {
                "raw": raw,
                "compact": compact,
                "spaced": spaced,
                "official": score(puzzle, raw)["solved"],
                "diagnostic": score(puzzle, compact)["solved"],
            }
        )
    return checks


def inspect_spacing(live=None, *, attempt=1):
    """Compare both methods on a saved run and optionally on the learner's run."""
    data = json.loads(ARCHIVE.read_text())
    archived = {arm: archived_samples(data, 43, arm, 100) for arm in ARMS}
    if not 1 <= attempt <= len(archived["opd"]):
        print(f"Pick an attempt from 1 to {len(archived['opd'])}.")
        return
    sample = archived["opd"][attempt - 1]
    check = check_spacing([sample])[0]
    print(f"Saved Quick benchmark · seed 43 · distilled attempt {attempt}")
    print(f"Reply {check['raw']!r} → keypad retry {check['compact']!r}")
    print(f"Expected PIN {sample['puzzle']['answer']!r}")
    print("Official verdict ·", "open" if check["official"] else "locked")
    print("Retry verdict ·", "open" if check["diagnostic"] else "locked")

    def show(label, arms):
        print(f"\n{label} · final evaluation")
        for arm, method in ARMS.items():
            if arm not in arms:
                continue
            checks = check_spacing(arms[arm])
            n = len(checks)
            spaced = sum(c["spaced"] for c in checks)
            strict = sum(c["official"] for c in checks)
            diagnostic = sum(c["diagnostic"] for c in checks)
            print(
                f"{method} · {spaced} spaced replies · {strict}/{n} official "
                f"→ {diagnostic}/{n} on retry (+{diagnostic - strict})"
            )

    show("Saved Quick benchmark · seed 43", archived)
    if live:
        show(
            "Your live run",
            {arm: rows[-1]["samples"] for arm, rows in live.items() if rows},
        )
