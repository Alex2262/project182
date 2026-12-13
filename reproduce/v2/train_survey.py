"""List the paper's 20 survey runs or train one locally from its recorded configuration."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "survey_training"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="exact run name printed by the default listing")
    parser.add_argument("--output", type=Path, help="new directory for checkpoints and logs")
    args = parser.parse_args()
    plan = json.loads((ROOT / "data/survey_plan.json").read_text())
    for config in plan["configs"]:
        for name, digest in config["source_sha256"].items():
            if hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Training source differs from receipt: {name}")
    runs = {c["run_name"]: c for c in plan["configs"]}
    if not args.run:
        print("\n".join(sorted(runs)))
        return
    if not args.output or args.run not in runs:
        parser.error("Choose a listed --run and a new --output directory")
    sys.path.insert(0, str(SOURCE))
    # The experiment writes its log locally when W&B is unavailable.
    sys.modules["wandb"] = None
    import torch
    from forecast_context_train import run

    if not torch.cuda.is_available():
        parser.error("Training requires the CUDA software stack documented in README.md")
    config = runs[args.run]
    result = run(config, args.output)
    if result["status"] != "finished":
        raise RuntimeError(f"Run ended at step {result['completed_steps']} ({result['status']})")
    receipts = json.loads((ROOT / "data/survey_receipts.json").read_text())
    expected = next(r for r in receipts if r["run_name"] == args.run)
    if result["training_data_sha256"] != expected["training_data_sha256"]:
        raise ValueError("Completed training did not use the recorded examples")
    print(f"{args.run}: {result['completed_steps']} steps; training data digest verified")


if __name__ == "__main__":
    main()
