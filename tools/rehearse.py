"""Execute the notebook as shipped or switch only the learner’s training horizon."""

import argparse
import os
import tempfile
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def run(*, mode=None):
    start = time.monotonic()
    from lab.check import source_digest

    root = Path(__file__).resolve().parents[1]
    out = Path(os.getenv("LAB_RUNS", root / "runs"))
    out.mkdir(exist_ok=True, parents=True)
    session = Path(tempfile.mkdtemp(prefix="rehearsal-", dir=out))
    (session / "source.sha256").write_text(source_digest() + "\n")
    nb = nbformat.read(root / "Distillation_Lab.ipynb", as_version=4)
    settings = next(cell for cell in nb.cells if cell.id == "settings")
    defaults = [m for m in ("quick", "race") if f'RUN_MODE = "{m}"' in settings.source]
    if len(defaults) != 1:
        raise ValueError("Cannot identify the default training mode.")
    default = defaults[0]
    if mode is not None:
        settings.source = settings.source.replace(
            f'RUN_MODE = "{default}"', f'RUN_MODE = "{mode}"'
        )
    steps = 300 if (mode or default) == "race" else 100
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
        required = [
            f"Ready for two independent {steps}-step runs",
            "GRPO · completed in",
            "Distillation · completed in",
            "Session elapsed",
        ]
        if 'TASK = "prism"' in settings.source:
            required.extend(
                ["0/128 official → 88/128 on retry", "Your live run · final evaluation"]
            )
        for expected in required:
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
    mode = parser.add_mutually_exclusive_group()
    for name in ("quick", "race"):
        mode.add_argument(f"--{name}", dest="mode", action="store_const", const=name)
    run(mode=parser.parse_args().mode)
