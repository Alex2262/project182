"""Rebuild Figures 1–5 of the submitted report from the released measurements."""

import argparse
from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "outputs/submitted/figures")
    args = parser.parse_args()
    subprocess.run(
        [sys.executable, str(root / "reproduce/v2/reproduce_figures.py"),
         "--output", str(args.output.resolve())], check=True,
    )
    print(f"Five figures written as PDF and PNG in {args.output.resolve()}")
