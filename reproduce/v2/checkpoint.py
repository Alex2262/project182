"""Inspect, smoke-test, or evaluate an inference checkpoint from the V2 release."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "runtime/src"))


class CachedForecaster:
    """Match the 512-transition cached forwards used to score the rich controller."""
    def __init__(self, model):
        self.model = model

    def eval(self):
        self.model.eval()
        return self

    def __call__(self, tokens):
        import torch
        cache = None
        parts = []
        for chunk in tokens.split(512, dim=1):
            part, cache = self.model(chunk, states=cache, return_state=True)
            parts.append(part)
        return torch.cat(parts, dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--mode", choices=("inspect", "smoke", "canonical"), default="inspect")
    parser.add_argument("--catalog", type=Path, default=ROOT / "checkpoint_index.json",
                        help="SHA-256 model catalog (defaults to the original V2 release)")
    parser.add_argument("--output", type=Path, help="canonical prediction archive (.npz)")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--cache-dir", type=Path, help="directory for generated canonical inputs")
    args = parser.parse_args()
    if args.mode == "canonical" and (not args.output or args.output.suffix != ".npz" or args.batch < 1):
        parser.error("canonical evaluation requires --output ending in .npz and a positive batch size")
    import torch
    with args.checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    catalog = json.loads(args.catalog.read_text())
    matches = [r for r in catalog if r["sha256"] == digest]
    if len(matches) != 1:
        parser.error("File digest does not identify a model in the selected checkpoint catalog")
    info = matches[0]
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if info["source_sha256"] != payload["source_sha256"]:
        raise ValueError("Training checkpoint fingerprint disagrees with the index")
    config = payload["config"]["model"]
    print(json.dumps(dict(**info, config=config, state_tensors=len(payload["model"])), indent=2))
    if args.mode == "inspect":
        return
    from forecast_reference import build_reference_forecaster
    if not torch.cuda.is_available():
        parser.error("The paper's inference path requires CUDA")
    os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")
    os.environ.setdefault("FLA_CONV_BACKEND", "triton")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = build_reference_forecaster(config)
    model.load_state_dict(payload["model"], strict=True)
    model.to("cuda").eval().requires_grad_(False)
    if args.mode == "smoke":
        from forecast_data import sample_streams, transition_tokens
        values = sample_streams(123, 2, 512)["values"]
        x = torch.as_tensor(transition_tokens(values), dtype=torch.float32, device="cuda")
        with torch.inference_mode():
            y = model(x)
        if y.shape != (2, 512) or not torch.isfinite(y).all():
            raise ValueError("Expected 512 finite forecasts for each of two series")
        print("Final forecasts on the two smoke series:", y[:, -1].tolist())
        return
    import numpy as np
    from ar1_mixer_survey_eval import evaluate
    backend = f"cuda torch {torch.__version__}, {config['precision']} whole-sequence"
    if info["group"] == "rich":
        model = CachedForecaster(model)
        backend = f"cuda torch {torch.__version__}, {config['precision']} cached, chunk 512"
    metadata = dict(model=info["model"], seed=info["seed"], train_length=info["train_length"],
                    checkpoint_sha256=info["source_sha256"], release_sha256=digest, backend=backend)
    predictions = evaluate(model, metadata, cache_dir=args.cache_dir, ordinary_batch_size=args.batch,
                           packet_batch_size=args.batch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **predictions)
    tmp.replace(args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
