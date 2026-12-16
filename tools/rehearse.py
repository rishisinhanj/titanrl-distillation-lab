"""Execute every unmodified notebook cell, saving a diagnostic copy outside Git."""

import os
import tempfile
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def run():
    start = time.monotonic()
    from lab.check import source_digest

    root = Path(__file__).resolve().parents[1]
    out = Path(os.getenv("LAB_RUNS", root / "runs"))
    out.mkdir(exist_ok=True, parents=True)
    session = Path(tempfile.mkdtemp(prefix="rehearsal-", dir=out))
    (session / "source.sha256").write_text(source_digest() + "\n")
    nb = nbformat.read(root / "Distillation_Lab.ipynb", as_version=4)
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
        for expected in (
            "GRPO · completed in",
            "Distillation · completed in",
            "Session elapsed",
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
    run()
