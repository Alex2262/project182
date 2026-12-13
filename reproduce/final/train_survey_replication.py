"""List the ten final survey configurations or train one on a local CUDA GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "reproduce/v2/survey_training"
RECEIPTS = ROOT / "results/2026-12-12-ar1-mixer-seed187/receipts"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="exact configuration name from the default listing")
    parser.add_argument("--output", type=Path, help="new directory for model weights and training logs")
    args = parser.parse_args()
    configs = json.loads((RECEIPTS / "plan.json").read_text())["configs"]
    for config in configs:
        for name, expected in config["source_sha256"].items():
            if hashlib.sha256((SOURCES / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Original training source digest mismatch: {name}")
    if args.run is None:
        print("\n".join(sorted(c["run_name"] for c in configs)))
        return
    runs = {cfg["run_name"]: cfg for cfg in configs}
    if args.run not in runs or args.output is None:
        parser.error("choose a listed --run and provide --output")
    cfg = runs[args.run]
    receipt = json.loads((RECEIPTS / f"{args.run}.json").read_text())
    # The archived trainer writes local logs if its optional W&B import fails.
    sys.modules["wandb"] = None
    sys.path.insert(0, str(SOURCES))
    import torch
    from forecast_context_train import run

    if not torch.cuda.is_available():
        parser.error("training requires CUDA and the software versions in the V2 guide")
    result = run(cfg, args.output)
    if (result["status"] != "finished" or result["completed_steps"] != receipt["completed_steps"]
            or result["training_data_sha256"] != receipt["training_data_sha256"]):
        raise RuntimeError("Completion status or training data differs from the recorded run")
    print(f"Verified {result['completed_steps']} steps and the training data SHA-256.")


if __name__ == "__main__":
    main()
