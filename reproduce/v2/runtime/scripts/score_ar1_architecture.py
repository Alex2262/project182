"""Score one checkpoint on the shared AR(1) ordinary and evidence-packet inputs.

Usage: python scripts/score_ar1_architecture.py forecasts.npz --out scores.csv

Save one NPZ with np.savez, using these keys:

* series_ids: integer IDs covering 0..2047 exactly once, aligned across both
  prediction arrays. Rows may appear in any order.
* histories: 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536.
* levels: ["low", "high"]. branches: ["original", "alternative"].
  delays: [0, 8192] after the packet, at positions 8704 and 16896.
* ordinary: [series, history]. packet: [series, level, branch, delay].
  Both hold the actual scalar next-observation forecasts, not differences.
* metadata: np.array(json.dumps({...})), with fields model, seed, train_length,
  checkpoint_sha256, backend (including inference precision), and input_hashes.
  input_hashes must contain ordinary_fp32_sha256, alternative_block_sha256,
  and prefix_sha256 (mapping low and high to individual digests). Record hashes
  of the canonical arrays actually used by the evaluator, in canonical row
  order, before batching or casting. Hash contiguous array bytes, without
  the NPY header. The arrays are available via src/gate_rescue_data.py.

The output includes separate model and Bayes rows. Confidence intervals use
2,000 paired bootstrap resamples of entire series, conditional on this checkpoint.
Packet response MSE divided by Bayes response energy is labeled relative_response_mse.
When prior strengths are combined, their two normalized scores carry equal weight.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from score_gate_rescue import DELAYS, ROOT, csvwrite, packet_metrics, read_protocol, row


RESPONSE_PROTOCOL = ROOT / "config/evaluation/ar1_response_v1.json"
INPUT_HASHES = ("ordinary_fp32_sha256", "alternative_block_sha256", "prefix_sha256")


def load_inputs(path):
    config, refs = read_protocol()
    protocol = json.loads(RESPONSE_PROTOCOL.read_text())
    packet = protocol["packet"]
    if (packet["levels"] != ["low", "high"] or packet["branches"] != ["original", "alternative"]
            or packet["delays"] != list(DELAYS)):
        raise ValueError("Packet axis definitions disagree with the scoring formulas")
    verification = ROOT / protocol["input_provenance"]
    manifest = json.loads(verification.read_text())["eval"]["manifest"]
    expected = {key: manifest[key] for key in INPUT_HASHES}
    if expected != protocol["input_hashes"] or manifest["packet_references_sha256"] != protocol["packet_references_sha256"]:
        raise ValueError("Protocol fingerprints disagree with the archived input verification")
    with np.load(verification.with_name("packet_bayes_reference.npz"), allow_pickle=False) as f:
        np.testing.assert_array_equal(f["levels"], [*packet["levels"], "natural"])
        np.testing.assert_array_equal(f["branches"], packet["branches"])
        np.testing.assert_array_equal(f["times"], packet["read_positions"])
        targets = f["bayes"]
    if hashlib.sha256(np.ascontiguousarray(targets).tobytes()).hexdigest() != manifest["packet_references_sha256"]:
        raise ValueError("Packet Bayes targets differ from the archived generation manifest")
    with np.load(path, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["histories"], refs["histories"])
        np.testing.assert_array_equal(f["levels"], packet["levels"])
        np.testing.assert_array_equal(f["branches"], packet["branches"])
        np.testing.assert_array_equal(f["delays"], DELAYS)
        meta = json.loads(f["metadata"].item())
        if meta.get("input_hashes") != expected:
            raise ValueError("Forecasts used different ordinary or packet inputs")
        for name in ("model", "backend"):
            if not isinstance(meta.get(name), str) or not meta[name].strip():
                raise ValueError(f"Missing {name} in prediction metadata")
        if meta["model"].lower() == "bayes":
            raise ValueError("The name bayes is reserved for the exact reference")
        if type(meta.get("seed")) is not int or type(meta.get("train_length")) is not int or meta["train_length"] <= 0:
            raise ValueError("Expected an integer seed and positive training length")
        sha = meta.get("checkpoint_sha256", "")
        if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("Expected a lowercase SHA-256 identifying the evaluated checkpoint")
        n = config["series_count"]
        ids = f["series_ids"]
        if ids.shape != (n,) or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("Expected one integer row ID per canonical series")
        order = np.argsort(ids)
        np.testing.assert_array_equal(ids[order], np.arange(n), err_msg="Missing or duplicate series IDs")
        preds = {}
        for domain, shape in (("ordinary", (n, len(refs["histories"]))), ("packet", (n, 2, 2, 2))):
            arr = f[domain]
            if arr.shape != shape or arr.dtype.kind != "f" or not np.isfinite(arr).all():
                raise ValueError(f"Expected finite floating point forecasts in {domain} with shape {shape}")
            preds[domain] = arr[order].astype(np.float64)
    return meta, preds, refs, targets[:, :2]


def score(path):
    meta, preds, ordinary_ref, packet_ref = load_inputs(path)
    n = len(packet_ref)
    rng = np.random.default_rng(93120741)
    weights = np.vstack([np.ones((1, n)), rng.multinomial(n, np.full(n, 1/n), size=2000)]) / n
    model, seed = meta["model"], meta["seed"]
    scores = packet_metrics({"bayes": packet_ref, model: preds["packet"]}, seed, weights)
    for name, forecast in (("bayes", ordinary_ref["bayes"]), (model, preds["ordinary"])):
        mse = weights @ (forecast - ordinary_ref["oracle"])**2
        for j, history in enumerate(ordinary_ref["histories"]):
            scores[seed, name, "ordinary", "", int(history), "oracle_mse"] = mse[:, j]
    details = {k: meta[k] for k in ("train_length", "checkpoint_sha256", "backend")}
    return [dict(row(k, values), **details) for k, values in scores.items()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    csvwrite(args.out, score(args.predictions))
