"""Compare frozen GDN schedules on natural and equal-strength packet pairs.

Reads archived native forecasts and optional raw/{arm}_s{seed}.npz from the
final schedule experiment. No GPU, model weights, or generated examples needed.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from score_ar1_packet import LAGS, PREFIXES, scores, weights
from score_ar1_strength_sweep import load_model, load_reference


ROOT = Path(__file__).resolve().parents[1]
NAT = ROOT / "results/2026-12-06-ar1-evidence-packet"
REV = ROOT / "results/2026-12-07-v2-revision"
STRENGTH = ROOT / "results/2026-12-07-v2-strength-sweep"
DECAY = ROOT / "report/v2/data/decay_full_scale"
OUT = ROOT / "results/2026-12-12-final-schedule-packets"
SEED_IDS = np.arange(2048)
BRANCHES = ["original", "alternative"]
METRICS = ("gain_arrival_long", "gain_late_long", "normalized_mse_arrival_long",
           "normalized_mse_late_long", "long_short_arrival", "reduction_weak_direction",
           "reduction_unit_direction")


def read(path):
    return json.loads(path.read_text())


def references():
    protocol = read(ROOT / "config/evaluation/ar1_comparison_v1.json")
    meta = read(NAT / "cpu_inputs.json")
    assert meta["reference_array_sha256"] == protocol["reference_array_sha256"]
    for prepared in (NAT, REV / "natural"):
        checks = read(prepared / "prepared_inputs.json")
        for key in ("inputs_sha256", "reference_array_sha256"):
            if checks[key] != meta[key]:
                raise ValueError(f"Natural-packet inputs differ in {prepared} ({key})")
    with np.load(NAT / "cpu_references.npz", allow_pickle=False) as f:
        for key, value in (("series_id", SEED_IDS), ("prefix", PREFIXES), ("lag", LAGS)):
            np.testing.assert_array_equal(f[key], value)
        natural = f["bayes_delta"][:, :, [0, 3]]
        np.testing.assert_allclose(natural, (f["bayes_alternative"] - f["bayes_original"])[:, :, [0, 3]])
    # The frozen strength reference uses float32 model inputs. The historical
    # natural-packet scorer uses its own archived reference at each lag.
    strength, _, digests = load_reference(STRENGTH)
    return natural, strength[:, [0, 2, 4], :], meta["inputs_sha256"], digests


def historical(model, seed, natural_bayes, digests):
    label = f"{model}_s{seed}"
    folder = NAT if seed in (185, 186) else REV / "natural"
    checks = (read(NAT / "checkpoint_checks.json")[label] if folder == NAT
              else read(folder / f"{label}_checks.json"))
    if checks["weight_hash_before"] != checks["weight_hash_after"] or checks["evaluated_series"] != 2048:
        raise ValueError(f"Invalid natural-packet checkpoint check: {label}")
    with np.load(folder / "raw" / f"{label}.npz", allow_pickle=False) as f:
        for k, v in (("anchor_id", SEED_IDS), ("prefixes", PREFIXES), ("lags", LAGS),
                     ("model", model), ("seed", seed)):
            np.testing.assert_array_equal(f[k], v, err_msg=label)
        np.testing.assert_allclose((f["bayes_b"] - f["bayes_a"])[:, :, [0, 3]], natural_bayes,
                                   atol=1e-13, rtol=1e-13)
        natural = (f["native_b"].astype(float) - f["native_a"].astype(float))[:, :, [0, 3]]
    pair, strength, info = load_model(REV / "strength_sweep/predictions" / f"{label}.npz", digests)
    if pair != (model, seed) or info["checkpoint_sha256"] != checks["checkpoint_sha256"]:
        raise ValueError(f"Different natural and strength checkpoints: {label}")
    return natural, strength[:, [0, 2, 4], :]


def known_weights():
    hashes = {}
    for meta in read(DECAY / "resolved_plan.json")["checkpoints"]:
        for arm in ("original_gdn", "test_coupled"):
            hashes[arm, meta["seed"]] = meta["sha256"]
    for entry in read(DECAY / "manifests.json"):
        m = entry["manifest"]
        if m["arm"] in ("rls", "coupled_train", "base"):
            hashes[m["arm"], m["seed"]] = m["checkpoint_sha256"]
    return hashes


def replication_index(directory):
    if directory is None:
        return {}
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    manifests = {}
    for path in directory.rglob("replication_manifest.json"):
        raw = path.read_bytes()
        manifests[hashlib.sha256(raw).hexdigest()] = json.loads(raw)
    return manifests


def scheduled(path, hashes, replications, nat_inputs, strength_hash):
    with np.load(path, allow_pickle=False) as f:
        key = (str(f["arm"].item()), int(f["seed"].item()))
        origin = str(f["checkpoint_origin"].item())
        checkpoint = str(f["checkpoint_sha256"].item())
        if origin == "independent_replication":
            arm, seed = key
            manifests_id = str(f["training_manifest_sha256"].item())
            if manifests_id not in replications:
                raise ValueError(f"Supply the matching replication_manifest.json via --replication-manifests: {path}")
            manifest = replications[manifests_id]
            training_arm = "base" if arm == "test_coupled" else arm
            expected = dict(arm=training_arm, seed=seed, checkpoint_sha256=checkpoint, completed_steps=2500,
                            replication_run_id=str(f["replication_run_id"].item()), checkpoint_origin=origin)
            if (training_arm not in ("base", "rls", "coupled_train") or
                    training_arm != f["training_arm"].item() or
                    any(manifest.get(k) != v for k, v in expected.items())):
                raise ValueError(f"Checkpoint identity differs from training manifest: {path}")
            group = f"{origin}/{expected['replication_run_id']}"
        elif origin == "archived_v2" and hashes.get(key) == checkpoint:
            group = "archived_v2_schedule"
        else:
            raise ValueError(f"Unexpected checkpoint: {key} in {path}")
        if json.loads(f["natural_inputs_sha256"].item()) != nat_inputs or f["strength_inputs_sha256"].item() != strength_hash:
            raise ValueError(f"Input hashes differ: {path}")
        for name, axis in (("series_id", SEED_IDS), ("prefixes", PREFIXES), ("lags", [0, 8192]),
                           ("branches", BRANCHES), ("scales", [.8, 1., 1.2])):
            np.testing.assert_array_equal(f[name], axis, err_msg=str(path))
        natural, strength = (f[name].astype(float) for name in ("natural_pred", "strength_pred"))
        if natural.shape != (2048, 2, 2, 2) or strength.shape != (2048, 3, 2, 2):
            raise ValueError(f"Incomplete forecast coverage: {path}")
        if not np.isfinite(natural).all() or not np.isfinite(strength).all():
            raise ValueError(f"Nonfinite forecasts: {path}")
        np.testing.assert_array_equal(natural[:, 1], strength[:, 1])
    return (group, *key), natural[:, :, 1] - natural[:, :, 0], strength[:, :, 1] - strength[:, :, 0]


def ratio(num, den):
    lo, hi = np.quantile(den[1:], [.025, .975])
    if lo <= 0 <= hi or np.any(den == 0):
        return np.full_like(num, np.nan)
    return num / den


def measure(natural, strength, bn, bs, w):
    s = scores(bn, natural, w)
    out = dict(gain_arrival_long=s["gain"][:, 1, 0], gain_late_long=s["gain"][:, 1, 1],
               normalized_mse_arrival_long=s["normalized_sse"][:, 1, 0],
               normalized_mse_late_long=s["normalized_sse"][:, 1, 1],
               long_aligned=s["aligned_change"][:, 1, 0], short_aligned=s["aligned_change"][:, 0, 0])
    for index, name in ((0, "weak"), (1, "unit")):
        direction = bs[:, index, 0]
        proj = w @ (strength[:, [0, 2], 0] * direction[:, None])
        out[f"reduction_{name}_direction"] = 1 - ratio(proj[:, 1], proj[:, 0])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--raw", type=Path, help="Defaults to the raw/ subdirectory of --out")
    parser.add_argument("--replication-manifests", type=Path,
                        help="Root of local independent-replication training manifests")
    parser.add_argument("--matched-seeds", nargs="+", type=int,
                        help="Restrict independent arms to a complete matched set of training seeds")
    args = parser.parse_args()
    bn, bs, nat_inputs, digests = references()
    w = weights(len(SEED_IDS))
    results = {("reference", "bayes", "reference"): measure(bn, bs, bn, bs, w)}
    for model in ("original_gdn", "transformer"):
        for seed in (185, 186, 187):
            y, z = historical(model, seed, bn, digests)
            results["archived", model, seed] = measure(y, z, bn, bs, w)
    hashes = known_weights()
    manifest_dir = args.replication_manifests
    if manifest_dir is None and (args.out / "training_manifests").is_dir():
        manifest_dir = args.out / "training_manifests"
    replications = replication_index(manifest_dir)
    raw = args.raw or (args.out / "raw")
    # The detached training worker keeps its ordinary and counterfactual
    # predictions together; select only the packet artifacts in that layout.
    packet_paths = sorted([*raw.glob("*.npz"), *raw.glob("*_s*/packet/*/*.npz")])
    if args.raw and not packet_paths:
        raise FileNotFoundError(f"No schedule packet predictions in {raw}")
    for path in packet_paths:
        key, y, z = scheduled(path, hashes, replications, nat_inputs, digests["input_sha256"])
        if (args.matched_seeds and key[0].startswith("independent_replication/")
                and key[2] not in args.matched_seeds):
            continue
        if key in results:
            raise ValueError(f"Duplicate model/seed: {key}")
        results[key] = measure(y, z, bn, bs, w)
    if args.matched_seeds:
        required = {(arm, seed) for arm in ("base", "test_coupled", "coupled_train", "rls")
                    for seed in args.matched_seeds}
        batches = {g for g, _, _ in results if g.startswith("independent_replication/")}
        if len(batches) != 1 or {(m,s) for g,m,s in results if g in batches} != required:
            raise ValueError("The requested seeds need all four independent schedule policies")

    def complete(metrics):
        return {**metrics, "long_short_arrival": ratio(metrics["long_aligned"], metrics["short_aligned"])}

    rows = []

    def emit(group, model, seed, seeds, values, comparator=""):
        for m in METRICS:
            v = values[m]
            ok = np.isfinite(v).all()
            lo, hi = np.quantile(v[1:], [.025, .975]) if ok else ("", "")
            rows.append(dict(source=group, model=model, comparison=comparator, seed=seed,
                             seeds_included=",".join(map(str, seeds)), metric=m, estimate=v[0] if ok else "",
                             low95=lo, high95=hi, status="resolved" if ok else "unresolved denominator"))

    def mean(values):
        return {k: np.mean([v[k] for v in values], axis=0) for k in values[0]}

    for (group, model, seed), metrics in results.items():
        emit(group, model, seed, [] if seed == "reference" else [seed], complete(metrics))
    for group, model in sorted({(g, m) for g, m, s in results if s != "reference"}):
        ids = sorted(s for g, m, s in results if (g, m) == (group, model))
        emit(group, model, "mean", ids, complete(mean([results[group, model, s] for s in ids])))
        if group == "archived" or model in ("base", "original_gdn"):
            continue
        if group.startswith("independent_replication/"):
            comparators = ["base"]
        else:
            comparators = ["original_gdn"] if model == "test_coupled" else ["base", "original_gdn"]
        for comparator in comparators:
            paired = [s for s in ids if (group, comparator, s) in results]
            if not paired:
                continue
            lhs, rhs = ([results[group, arm, s] for s in paired] for arm in (model, comparator))
            for seed, a, b in list(zip(paired, lhs, rhs)) + [("mean", mean(lhs), mean(rhs))]:
                x, y = complete(a), complete(b)
                delta = {k: x[k] - y[k] for k in METRICS}
                emit(group, model, seed, paired if seed == "mean" else [seed], delta, comparator)
    args.out.mkdir(exist_ok=True, parents=True)
    name = "matched_grid_metrics.csv" if args.matched_seeds else "packet_metrics.csv"
    with (args.out / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
