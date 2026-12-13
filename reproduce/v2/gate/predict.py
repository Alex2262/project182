"""CPU reference inference for the released B/D final-layer gate corrections."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def rmsnorm(x, scale):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * scale


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def smoke_inputs():
    # Two deterministic short series, used only for agreement with the original evaluator.
    innovations = np.random.default_rng(182).normal(0, 0.5, size=(2, 64))
    y = np.zeros((2, 65), dtype=np.float32)
    for t in range(64):
        y[:, t+1] = (0.3, -0.7) * y[:, t] + innovations[:, t]
    return y


@torch.inference_mode()
def forecast(weights, correction, observations, activate_after):
    """Forecast one observation ahead. The optional native prefix counts transitions."""
    y = torch.as_tensor(observations, dtype=torch.float32)
    if y.ndim == 1:
        y = y.unsqueeze(0)
    if y.ndim != 2 or min(y.shape) < 1 or y.shape[1] < 2 or not torch.isfinite(y).all():
        raise ValueError("Supply finite observations with shape [series, transitions+1]")
    steps = y.shape[1] - 1
    if not 0 <= activate_after <= steps:
        raise ValueError("The native prefix must fit within the supplied history")
    x = F.linear(torch.stack((y[:, :-1], y[:, 1:]), -1), weights["input.weight"], weights["input.bias"])
    lagged_energy = F.pad((4 * y[:, :-2].square()).cumsum(1), (1, 0))
    for i in range(4):
        prefix = f"backbone.layers.{i}."
        w = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
        normed = rmsnorm(x, w["attn_norm.weight"])
        projected = {}
        for name in "qkv":
            signal = F.linear(normed, w[f"attn.{name}_proj.weight"]).transpose(1, 2)
            filt = w[f"attn.{name}_conv1d.weight"]
            causal = F.conv1d(F.pad(signal, (filt.size(2)-1, 0)), filt, groups=signal.size(1))
            projected[name] = F.silu(causal.transpose(1, 2)).unflatten(-1, (4, -1))
        q, k, v = (projected[name] for name in "qkv")
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        base_a, base_b, g = [F.linear(normed, w[f"attn.{name}_proj.weight"]) for name in "abg"]
        state = x.new_zeros(len(y), 4, v.size(-1), k.size(-1))
        reads = []
        for t in range(steps):
            key = k[:, t]
            old_value = (state @ key.unsqueeze(-1)).squeeze(-1)
            a, b = base_a[:, t], base_b[:, t]
            if i == 3 and correction is not None and t >= activate_after:
                offset = correction["bias"] + correction["clock"] * math.log1p(t)
                offset = offset + lagged_energy[:, t, None, None].log1p() * correction["precision"]
                offset = offset + torch.einsum("hrv,bhv->bhr", correction["proj"], old_value)
                a, b = a + offset[..., 0], b + offset[..., 1]
            keep = (-w["attn.A_log"].exp() * F.softplus(a + w["attn.dt_bias"])).exp()
            update = b.sigmoid()[..., None] * (v[:, t] - keep[..., None] * old_value)
            state = keep[..., None, None] * state + update.unsqueeze(-1) * key.unsqueeze(-2)
            reads.append((state @ q[:, t].unsqueeze(-1)).squeeze(-1) / math.sqrt(k.size(-1)))
        reads = rmsnorm(torch.stack(reads, dim=1), w["attn.o_norm.weight"])
        x = x + F.linear((reads * F.silu(g.unflatten(-1, (4, -1)))).flatten(-2), w["attn.o_proj.weight"])
        normed = rmsnorm(x, w["mlp_norm.weight"])
        gate, up = [F.linear(normed, w[f"mlp.{name}_proj.weight"]) for name in ("gate", "up")]
        x = x + F.linear(F.silu(gate)*up, w["mlp.down_proj.weight"])
    x = rmsnorm(x[:, -1], weights["backbone.norm.weight"])
    return F.linear(x, weights["output.weight"], weights["output.bias"]).squeeze(-1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("backbone", type=Path, help="Native 512-trained GDN asset")
    cli.add_argument("correction", type=Path, help="B or D coefficient asset from the same seed")
    cli.add_argument("--observations", type=Path, help="Optional .npy array [series, observations]")
    cli.add_argument("--activate-after", type=int, default=0, help="Native prefix in transitions (default 0)")
    args = cli.parse_args()
    receipts = json.loads(Path(__file__).with_name("smoke_reference.json").read_text())
    fitted = torch.load(args.correction, map_location="cpu", weights_only=True)
    seed, arm = fitted["seed"], fitted["arm"]
    receipt = receipts[f"{seed}-{arm}"]
    if digest(args.correction) != receipt["correction_sha256"]:
        raise ValueError("Gate coefficients differ from the released asset")
    parent = torch.load(args.backbone, map_location="cpu", weights_only=True)
    if (parent["source_sha256"] != fitted["original_backbone_checkpoint_sha256"]
            or parent["source_sha256"] != receipt["parent_source_sha256"]
            or digest(args.backbone) != receipt["parent_release_sha256"]):
        raise ValueError("This correction requires its own native GDN checkpoint")
    params = fitted["params"]
    if arm == "B" and torch.count_nonzero(params["precision"]):
        raise ValueError("Unexpected evidence input for correction B")
    torch.set_num_threads(1)
    y = smoke_inputs() if args.observations is None else np.load(args.observations, allow_pickle=False)
    prediction = forecast(parent["model"], params, y, args.activate_after)
    if args.observations is None and str(args.activate_after) in receipt["forecasts"]:
        torch.testing.assert_close(prediction, torch.tensor(receipt["forecasts"][str(args.activate_after)]),
                                   rtol=1e-4, atol=3e-5)
    print(json.dumps({"seed": seed, "correction": arm, "forecast": prediction.tolist()}))


if __name__ == "__main__":
    main()
