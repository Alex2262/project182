"""Verify the natural-packet and five-strength comparisons independently on CPU.

Run without arguments to check the bundled paired forecast differences and
score tables. --build-inputs REPOSITORY regenerates the compact inputs from
the original branch-level forecasts and records the source digests.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data" / "packet_revision"
SERIES = 2048
SEEDS = (185, 186, 187)
NATIVE = ("original_gdn", "transformer")
MODELS = (*NATIVE, "gdn_fp32", "B", "D")
PREFIXES = (512, 8192)
LAGS = (0, 512, 2048, 8192)
DELAYS = (0, 8192)
SCALES = (.8, .9, 1., 1.1, 1.2)
MATCH = dict(atol=1e-12, rtol=1e-9)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_inputs(repo):
    results = repo / "results"
    revision = results / "2026-12-07-v2-revision"
    original = results / "2026-12-06-ar1-evidence-packet"
    strength = results / "2026-12-07-v2-strength-sweep"
    files, data = {}, {}
    def record(path):
        files[str(path.relative_to(repo))] = digest(path)
        return path

    for model in NATIVE:
        for seed in SEEDS:
            folder = revision / "natural" if seed == 187 else original
            with np.load(record(folder / "raw" / f"{model}_s{seed}.npz")) as a:
                np.testing.assert_equal([str(a["model"].item()), str(a["seed"].item())], [model, str(seed)])
                np.testing.assert_array_equal(a["anchor_id"], np.arange(SERIES))
                np.testing.assert_array_equal(a["lags"], LAGS)
                np.testing.assert_array_equal(a["prefixes"], PREFIXES)
                b = a["bayes_b"] - a["bayes_a"]
                if "natural_bayes" in data:
                    np.testing.assert_allclose(b, data["natural_bayes"], atol=1e-13, rtol=1e-13)
                else:
                    data["natural_bayes"] = b
                data[f"natural_{model}_{seed}"] = a["native_b"].astype(float) - a["native_a"].astype(float)

    manifest_path = record(strength / "manifest.json")
    manifest = json.loads(manifest_path.read_text())
    ref_path = record(strength / "reference.npz")
    with np.load(ref_path) as a:
        np.testing.assert_array_equal(a["series_id"], np.arange(SERIES))
        np.testing.assert_array_equal(a["scales"], SCALES)
        np.testing.assert_array_equal(a["delays"], DELAYS)
        np.testing.assert_array_equal(a["branches"], ["original", "alternative"])
        data["strength_bayes"] = a["bayes"][..., 1] - a["bayes"][..., 0]
        data["relative_sxx"] = np.median(a["prefix_sxx"] / a["prefix_sxx"][:, 2:3], axis=0)
        assert manifest["posterior_match_max_pairwise"] < 1e-7
        assert manifest["input_sha256"] == a["input_sha256"].item()
        assert hashlib.sha256(a["bayes"].tobytes()).hexdigest() == manifest["references_sha256"]

    for model in MODELS:
        for seed in SEEDS:
            path = revision / "strength_sweep" / "predictions" / f"{model}_s{seed}.npz"
            with np.load(record(path)) as a:
                np.testing.assert_array_equal(a["series_ids"], np.arange(SERIES))
                np.testing.assert_array_equal(a["scales"], SCALES)
                np.testing.assert_array_equal(a["delays"], DELAYS)
                np.testing.assert_array_equal(a["branches"], ["original", "alternative"])
                meta = json.loads(a["metadata"].item())
                assert (meta["model"], meta["seed"]) == (model, seed)
                assert meta["reference_sha256"] == digest(ref_path) and meta["input_sha256"] == manifest["input_sha256"]
                pred = a["packet"].astype(float)
                assert pred.shape == (SERIES, len(SCALES), 2, len(DELAYS))
                data[f"strength_{model}_{seed}"] = pred[:, :, 1, :] - pred[:, :, 0, :]
    for model in NATIVE:
        for seed in SEEDS:
            np.testing.assert_array_equal(data[f"strength_{model}_{seed}"][:, 2, :],
                                          data[f"natural_{model}_{seed}"][:, 1, [0, 3]])
    if not all(np.isfinite(a).all() for a in data.values()):
        raise ValueError("Nonfinite forecast difference")
    target = DATA / "paired_differences_v1.npz"
    np.savez_compressed(target, **data)
    (DATA / "paired_provenance.json").write_text(json.dumps({
        "format": "B minus A in float64; axes are series, prefix or strength, delay",
        "series": SERIES, "seeds": SEEDS, "prefixes": PREFIXES, "lags": LAGS,
        "strength_scales": SCALES, "strength_delays": DELAYS,
        "source_sha256": files, "bundle_sha256": digest(target),
    }, indent=2) + "\n")


def verify():
    path = DATA / "paired_differences_v1.npz"
    provenance = json.loads((DATA / "paired_provenance.json").read_text())
    assert digest(path) == provenance["bundle_sha256"]
    rng = np.random.default_rng(93612070)
    weights = np.vstack([np.ones(SERIES), rng.multinomial(SERIES, np.full(SERIES, 1 / SERIES), 2000)]) / SERIES
    def mean(a):
        return (weights @ a.reshape(SERIES, -1)).reshape((-1, *a.shape[1:]))
    def check_row(raw, draws):
        expected = [draws[0], *np.quantile(draws[1:], [.025, .975])]
        actual = [float(raw[k]) for k in ("estimate", "low95", "high95")]
        np.testing.assert_allclose(actual, expected, **MATCH)
    def combine(scores, models):
        for m in models:
            for metric in scores[m, 185]:
                scores.setdefault((m, "mean"), {})[metric] = np.mean(
                    [scores[m, seed][metric] for seed in SEEDS], axis=0)
    natural, strength, reduced = {}, {}, {}
    with np.load(path, allow_pickle=False) as arrays:
        b = arrays["natural_bayes"]
        assert b.shape == (SERIES, len(PREFIXES), len(LAGS))
        rms = np.sqrt(mean(b**2))
        for m in NATIVE:
            for seed in SEEDS:
                y = arrays[f"natural_{m}_{seed}"]
                gain = mean(y * b) / rms**2
                natural[m, seed] = dict(gain=gain, aligned_change=gain*rms,
                    relative_to_entry_gain=gain/gain[..., :1], bayes_rms=rms,
                    model_rms=np.sqrt(mean(y**2)), normalized_sse=mean((y-b)**2)/rms**2)
        combine(natural, NATIVE)
        b = arrays["strength_bayes"]
        assert b.shape == (SERIES, len(SCALES), len(DELAYS))
        b0 = b[:, 2:3, :]
        bp = mean(b**2)
        for m in ("bayes", *MODELS):
            for seed in (("reference",) if m == "bayes" else SEEDS):
                y = b if m == "bayes" else arrays[f"strength_{m}_{seed}"]
                g = mean(y*b0) / bp[:, 2:3, :]
                err = mean((y-b)**2)
                strength[m, seed] = dict(common_gain=g, relative_arrival=g[..., :1] / g[:, 2:3, :1],
                    response_mse=err, response_rmse=np.sqrt(err), response_normalized_mse=err/bp)
                reduced[m, seed] = 1 - g[:, -1, 0] / g[:, 0, 0]
        combine(strength, MODELS)
        for m in MODELS:
            reduced[m, "mean"] = np.mean([reduced[m, s] for s in SEEDS], axis=0)
        evidence = arrays["relative_sxx"]

    row_count = {}
    def records(name):
        with (DATA / name).open() as file:
            rows = list(csv.DictReader(file))
        row_count[name] = len(rows)
        return rows
    def seed_id(row):
        return int(row["seed"]) if row["seed"].isdigit() else row["seed"]
    for row in records("natural.csv"):
        draws = natural[row["model"], seed_id(row)][row["metric"]]
        check_row(row, draws[:, PREFIXES.index(int(row["prefix"])), LAGS.index(int(row["lag"]))])
    for row in records("strength.csv"):
        s = SCALES.index(float(row["scale"]))
        np.testing.assert_allclose(float(row["median_series_sxx_relative_to_scale_1"]), evidence[s], **MATCH)
        draws = strength[row["model"], seed_id(row)][row["metric"]]
        check_row(row, draws[:, s, DELAYS.index(int(row["delay"]))])
    for row in records("reductions.csv"):
        s = seed_id(row)
        draws = reduced[row["model"], s]
        if row["compared_with"]:
            draws = draws - reduced[row["compared_with"], s]
        check_row(row, draws)

    expected_counts = {"natural.csv": 384, "strength.csv": 945, "reductions.csv": 37}
    if row_count != expected_counts:
        raise ValueError(f"Unexpected score coverage: {row_count}")
    for m in NATIVE:
        stats = natural[m, "mean"]
        f = stats["aligned_change"][0]
        gain = stats["gain"][0, 1]
        print(f"{m}: long/short aligned arrival {f[1,0]/f[0,0]:.6f}, "
              f"8k-prefix arrival/late gains {gain[0]:.6f} / {gain[-1]:.6f}")
    for m in ("bayes", *MODELS):
        seed = "reference" if m == "bayes" else "mean"
        print(f"{m}: weak-to-strong arrival reduction {100 * reduced[m, seed][0]:.3f}%")
    print("Verified point estimates and paired bootstrap intervals:", row_count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-inputs", type=Path, metavar="REPOSITORY")
    args = parser.parse_args()
    if args.build_inputs:
        build_inputs(args.build_inputs.resolve())
    verify()
