"""Audit the released predictions and regenerate the submitted paper's seven tables on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
SUBMITTED = ROOT / "reproduce/submitted"
V2 = ROOT / "reproduce/v2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/submitted")
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    inputs = json.loads((V2 / "provenance.json").read_text())["inputs"]
    for item in inputs:
        with (V2 / item["file"]).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"Source checksum differs for {item['file']}")

    with (out / "forecast_audit.log").open("w") as log:
        subprocess.run([sys.executable, str(V2 / "verify_results.py"), "--output", str(out)],
                       check=True, stdout=log)
    subprocess.run([sys.executable, str(SUBMITTED / "tables.py"), "--output", str(out / "tables")],
                   check=True)
    for number in range(1, 8):
        name = f"table-{number}.csv"
        if (out / "tables" / name).read_bytes() != (SUBMITTED / "tables" / name).read_bytes():
            raise ValueError(f"Regenerated {name} differs from the released values")
    for check in ["verify_figure5.py", "chronos/verify_chronos.py", "chronos/verify_sign.py", "toy/verify.py"]:
        subprocess.run([sys.executable, str(SUBMITTED / check)], check=True)

    print(f"Verified {len(inputs)} source files, the forecast and packet references, and seven tables.")
    print("The Table 3 reference-direction difference is documented in reproduce/submitted/TABLES.md.")
    print(f"Audit and CSV files: {out}")


if __name__ == "__main__":
    main()
