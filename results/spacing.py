"""Audit the post-hoc separator exercise against every saved strict solve mask."""

import argparse
import json
from pathlib import Path

from lab.spacing import archived_samples, check_spacing
from results.report import audit, load_pairs, require


def summarize(folder):
    data = json.loads((folder / "answers.json").read_text())
    require(
        (data["task"], data["split"]) == ("prism", "test"),
        "Expected Prism Lock test answers",
    )
    diagnostic = {}
    for pair in load_pairs(folder):
        audit(pair)
        seed = pair["seed"]
        require(
            pair["evaluation_seed"] == data["evaluation_seed"]
            and pair["steps"] == data["steps"],
            "Unexpected test suite or training horizon",
        )
        diagnostic[seed] = {}
        for arm, run in pair["arms"].items():
            checks = []
            for row in run["validation"]:
                samples = archived_samples(data, seed, arm, row["step"])
                results = check_spacing(samples)
                strict = "".join(str(r["official"]) for r in results)
                require(
                    strict == row["solve_mask"],
                    "Archived answers disagree with the official solve mask",
                )
                mask = "".join(str(r["diagnostic"]) for r in results)
                checks.append(
                    {
                        "step": row["step"],
                        "spaced": sum(r["spaced"] for r in results),
                        "official": row["solved"],
                        "diagnostic": mask.count("1"),
                        "diagnostic_mask": mask,
                    }
                )
            diagnostic[seed][arm] = checks
            print(
                seed,
                arm,
                "official → retry",
                [(r["official"], r["diagnostic"]) for r in checks],
            )
    return diagnostic


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--folder", type=Path, default=Path(__file__).resolve().parent / "prism-cue"
    )
    cli.add_argument(
        "--save",
        action="store_true",
        help="Write the separate diagnostic masks into the same folder.",
    )
    args = cli.parse_args()
    rows = summarize(args.folder)
    if args.save:
        (args.folder / "spacing.json").write_text(json.dumps(rows, indent=2) + "\n")
