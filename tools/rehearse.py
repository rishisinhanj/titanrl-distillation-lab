"""Execute the notebook as shipped or switch only the learner’s Race setting."""

import argparse
import os
import tempfile
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def run(*, race=False):
    start = time.monotonic()
    from lab.check import source_digest

    root = Path(__file__).resolve().parents[1]
    out = Path(os.getenv("LAB_RUNS", root / "runs"))
    out.mkdir(exist_ok=True, parents=True)
    session = Path(tempfile.mkdtemp(prefix="rehearsal-", dir=out))
    (session / "source.sha256").write_text(source_digest() + "\n")
    nb = nbformat.read(root / "Distillation_Lab.ipynb", as_version=4)
    if race:
        settings = next(cell for cell in nb.cells if cell.id == "settings")
        if settings.source.count('RUN_MODE = "quick"') != 1:
            raise ValueError("The default mode in the notebook has changed.")
        settings.source = settings.source.replace(
            'RUN_MODE = "quick"', 'RUN_MODE = "race"'
        )
    nbformat.validate(nb)
    print("Notebook diagnostics:", session, flush=True)

    def checkpoint(cell, cell_index, **kwargs):
        print(f"{time.monotonic() - start:.1f}s · {cell_index} · {cell.id}", flush=True)
        nbformat.write(nb, session / "Distillation_Lab.executed.ipynb")

    client = NotebookClient(
        nb,
        kernel_name="python3",
        timeout=1300,
        resources={"metadata": {"path": str(root)}},
        on_cell_start=checkpoint,
    )
    try:
        client.execute()
        text = "\n".join(
            output.get("text", "")
            for cell in nb.cells
            for output in cell.get("outputs", [])
        )
        settings = next(cell for cell in nb.cells if cell.id == "settings")
        bonus = 'TASK = "prism"' in settings.source
        for expected in (
            f"Ready for two independent {300 if race else 100}-step runs",
            "GRPO · completed in",
            "Distillation · completed in",
            "Session elapsed",
            *(
                ("0/128 official → 88/128 on retry", "Your live run · final evaluation")
                if bonus
                else ()
            ),
        ):
            if expected not in text:
                raise RuntimeError(f"Missing live execution evidence: {expected}")
        elapsed = time.monotonic() - start
        print(f"Live notebook complete in {elapsed:.1f} seconds", flush=True)
        if elapsed > 3000:
            raise TimeoutError("Notebook exceeded the 50-minute run budget.")
        (session / "duration_s.txt").write_text(f"{elapsed:.3f}\n")
    finally:
        nbformat.write(nb, session / "Distillation_Lab.executed.ipynb")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--race", action="store_true")
    run(race=parser.parse_args().race)
