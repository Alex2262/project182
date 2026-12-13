"""Regenerate the final paper's checks, tables, and figures from the release inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("final-outputs"))
    parser.add_argument("--verify-only", action="store_true", help="score and check the data without rendering figures")
    parser.add_argument("--from-branches", action="store_true",
                        help="rebuild packet differences from archived branch forecasts and verify source hashes")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "inputs.json").read_text())
    with tempfile.TemporaryDirectory(prefix="ar1-final-") as tmp:
        work = Path(tmp)
        for item in manifest:
            source = ROOT / item["source"]
            with source.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                    raise ValueError(f"File differs from the paper release: {source}")
            target = work / item["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        def run(name, *arguments):
            subprocess.run([sys.executable, str(work / name), *map(str, arguments)], cwd=work, check=True)
        (work / "tables").mkdir(exist_ok=True)
        if args.from_branches:
            repository = ROOT.parents[1]
            sources = json.loads((ROOT / "source_files.json").read_text())
            for item in sources:
                with (repository / item["path"]).open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                        raise ValueError(f"Source file differs from its recorded hash: {item['path']}")
            run("verify_packet_scores.py", "--build-inputs", repository)
            subset = work / "data/schedule_packet_replication/ordinary_64k.npz"
            if subset.is_file():
                import numpy as np
                archive = repository / "results/2026-12-12-final-schedule-replication/ordinary_predictions.npz"
                with np.load(subset) as compact, np.load(archive) as original:
                    indices = np.flatnonzero(original["histories"] == 65536)
                    if len(indices) != 1:
                        raise ValueError("Expected one 64k endpoint in the ordinary replication")
                    for name in compact.files:
                        arm, seed = name.rsplit("_s", 1)
                        np.testing.assert_array_equal(compact[name], original[f"canonical_{arm}_{seed}"][:, indices[0]])
        run("build_tables.py")
        run("verify_results.py")
        for name in ["verification.json", "revision_headlines.json"]:
            shutil.copyfile(work / name, output / name)
        if not args.verify_only:
            run("reproduce_figures.py", "--output", output / "figures")
            shutil.copytree(work / "tables", output / "tables", dirs_exist_ok=True)
    print(f"Verified {len(manifest)} release inputs. Outputs: {output}")


if __name__ == "__main__":
    main()
