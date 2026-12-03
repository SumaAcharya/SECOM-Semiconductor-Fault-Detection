"""Run Phase 1 -> Phase 4 notebooks in order.

Usage (from the repo root):
    python run_all_phases.py

Each notebook is executed with notebooks/ as the working directory, because
the notebooks read data with relative paths such as ../data. Executed copies
are written to notebooks/executed/ so the originals stay unchanged.
Stops at the first notebook that fails.
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
NB_DIR = ROOT / "notebooks"
OUT_DIR = NB_DIR / "executed"
PHASES = [
    "Phase1_Data_Analysis.ipynb",
    "Phase2_Model_Training.ipynb",
    "Phase3_Model_Improvement.ipynb",
    "Phase4.ipynb",
]


def run_notebook(name: str) -> None:
    path = NB_DIR / name
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=1800,
        kernel_name="python3",
        resources={"metadata": {"path": str(NB_DIR)}},
    )
    start = time.time()
    print(f"[run] {name} ...", flush=True)
    client.execute()
    OUT_DIR.mkdir(exist_ok=True)
    nbformat.write(nb, OUT_DIR / name)
    print(f"[ok]  {name} ({time.time() - start:.0f}s)", flush=True)


def main() -> int:
    for name in PHASES:
        try:
            run_notebook(name)
        except Exception as exc:  # stop at first failing phase
            print(f"[fail] {name}: {exc}", file=sys.stderr)
            return 1
    print("All phases finished. Executed copies are in notebooks/executed/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
