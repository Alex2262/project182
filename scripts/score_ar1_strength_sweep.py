"""Score frozen five-strength AR(1) packet forecasts on paired canonical series.

Input conventions: reference.npz bayes is [series, scale, delay, branch].
Model files store packet as [series, scale, branch, delay]. Only a complete
2,048-series model can enter any score, including partial-model diagnostics.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from score_ar1_packet import DRAW_SEED, BOOTSTRAPS, moments, weights


ROOT = Path(__file__).resolve().parents[1]
SCALES = np.array([.8, .9, 1., 1.1, 1.2])
BASE = 2
DELAYS = [0, 8192]
BRANCHES = ["original", "alternative"]
N = 2048
SEEDS = [185, 186, 187]
NAMES = {"original_gdn": "GDN", "transformer": "Transformer",
         "B": "Current-key correction", "D": "Current-key + evidence correction", "bayes": "Bayes"}
COLORS = {"original_gdn": "#bc561f", "transformer": "#14688d", "B": "#3b826a",
          "D": "#855396", "bayes": "#272727"}
REQUIRED = {(m, s) for m in NAMES if m != "bayes" for s in SEEDS}
ALLOWED = REQUIRED | {("gdn_fp32", s) for s in SEEDS}
FP32_CONTROLS = ("gdn_fp32", "B", "D")
CONTRASTS = {
    ("B", "gdn_fp32"): "matched correction effect",
    ("D", "gdn_fp32"): "matched correction effect",
    ("D", "B"): "matched added evidence input",
    ("transformer", "original_gdn"): "native architecture comparison",
    ("B", "original_gdn"): "secondary mixed-arithmetic comparison",
    ("D", "original_gdn"): "secondary mixed-arithmetic comparison",
    ("gdn_fp32", "original_gdn"): "numerical backend comparison",
}


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def load_reference(folder):
    manifest_path = folder / "manifest.json"
    ref_path = folder / "reference.npz"
    manifest = json.loads(manifest_path.read_text())
    native = json.loads((ROOT / "config/evaluation/ar1_comparison_v1.json").read_text())
    packet = json.loads((ROOT / "config/evaluation/ar1_response_v1.json").read_text())
    history = json.loads((ROOT / "results/2026-12-06-ar1-equal-length-precision/cpu_inputs.json").read_text())
    expected = {
        "protocol_id": "ar1_fixed_strength_v2",
        "protocol_sha256": sha_bytes((ROOT / "config/evaluation/ar1_fixed_strength_v2.json").read_bytes()),
        "canonical_reference_array_sha256": native["reference_array_sha256"],
        "anchor_reference_sha256": packet["packet_references_sha256"],
        "old_precision_inputs_through_arrival_sha256": history["inputs_sha256"],
        "original_packet_inputs_sha256": history["original_packet_inputs_sha256"],
    }
    for key, value in expected.items():
        if manifest[key] != value:
            raise ValueError(f"Frozen anchor or protocol differs: {key}")
    for scale, name in (("0.8", "low"), ("1.2", "high")):
        if manifest["prefix_sha256"][scale] != packet["input_hashes"]["prefix_sha256"][name]:
            raise ValueError(f"Original prefix hash differs for anchor {scale}")
    if not 0 <= manifest["posterior_match_max_pairwise"] < 1e-7:
        raise ValueError("The prior mean matching tolerance was exceeded")
    with np.load(ref_path, allow_pickle=False) as ref:
        check_axes(ref, "series_id")
        for name in ("protocol_sha256", "input_sha256"):
            if ref[name].item() != manifest[name] or not is_digest(manifest[name]):
                raise ValueError(f"Unverified reference {name}")
        values = ref["bayes"]
        if values.shape != (N, 5, 2, 2) or values.dtype != np.float64 or not np.isfinite(values).all():
            raise ValueError("Missing finite float64 Bayesian references")
        if sha_bytes(np.ascontiguousarray(values).tobytes()) != manifest["references_sha256"]:
            raise ValueError("Bayesian forecast digest differs")
        # Reference branch axis is last, unlike model files.
        delta = values[..., 1] - values[..., 0]
        sxx = ref["prefix_sxx"]
        if sxx.shape != (N, 5) or not np.isfinite(sxx).all() or (sxx <= 0).any() or (np.diff(sxx) <= 0).any():
            raise ValueError("Invalid measured prior evidence")
        if sha_bytes(np.ascontiguousarray(sxx).tobytes()) != manifest["prefix_sxx_sha256"]:
            raise ValueError("Measured prior evidence digest differs")
    # Model files include digests of complete input files.
    return delta, sxx, {"protocol_sha256": sha_bytes(manifest_path.read_bytes()),
                        "reference_sha256": sha_bytes(ref_path.read_bytes()),
                        "input_sha256": manifest["input_sha256"]}


def check_axes(data, id_key):
    ids = data[id_key]
    if not np.issubdtype(ids.dtype, np.integer):
        raise ValueError(f"Expected integer {id_key}")
    for key, expected in ((id_key, np.arange(N)), ("scales", SCALES), ("delays", DELAYS), ("branches", BRANCHES)):
        np.testing.assert_array_equal(data[key], expected, err_msg=key)


def load_model(path, expected):
    with np.load(path, allow_pickle=False) as data:
        check_axes(data, "series_ids")
        meta = json.loads(data["metadata"].item())
        if any(meta.get(k) != digest for k, digest in expected.items()):
            raise ValueError(f"Unmatched input/reference digest in {path}")
        model, seed = meta["model"], meta["seed"]
        if (model, seed) not in ALLOWED or not meta.get("backend") or not is_digest(meta.get("checkpoint_sha256")):
            raise ValueError(f"Unrecognized checkpoint metadata in {path}")
        if (model in FP32_CONTROLS and "FP32" not in meta["backend"]) or (
                model not in FP32_CONTROLS and "BF16" not in meta["backend"]):
            raise ValueError(f"Unexpected arithmetic for {model} in {path}")
        if model in ("B", "D") and not is_digest(meta.get("fit_sha256")):
            raise ValueError(f"Missing frozen gate fit digest in {path}")
        y = data["packet"].astype(np.float64)
        if y.shape != (N, 5, 2, 2) or not np.isfinite(y).all():
            raise ValueError(f"Forecast coverage or finite check failed in {path}")
        return (model, seed), y[:, :, 1, :] - y[:, :, 0, :], meta


def score(model, bayes, w):
    """Shapes [series,scale,delay]. Row zero in w is the unresampled estimate."""
    reference = bayes[:, BASE:BASE+1, :]
    current_power, projection, error = np.moveaxis(
        moments(w, bayes**2, model * reference, (model - bayes)**2), -1, 0
    )
    if np.any(current_power <= 0):
        raise ValueError("Packet responses of Bayes vanished")
    gain = projection / current_power[:, BASE:BASE+1, :]
    # Ratio is undefined when the base model arrival is indistinguishable from zero.
    denom = gain[:, BASE, 0]
    lo, hi = np.quantile(denom[1:], [.025, .975])
    response = np.full_like(gain[:, :, 0], np.nan)
    if not (lo <= 0 <= hi) and np.all(denom != 0):
        response = gain[:, :, 0] / denom[:, None]
    return {"common_gain": gain, "relative_arrival": response[..., None],
            "response_mse": error, "response_rmse": np.sqrt(error), "response_normalized_mse": error / current_power}


def tables(scores, evidence):
    rows = []
    for (model, seed), metrics in scores.items():
        for metric, draws in metrics.items():
            lo, hi = np.quantile(draws[1:], [.025, .975], axis=0)
            for si, scale in enumerate(SCALES):
                for k, delay in enumerate(DELAYS[:draws.shape[-1]]):
                    rows.append({"model": model, "seed": seed, "scale": scale, "delay": delay,
                                 "median_series_sxx_relative_to_scale_1": evidence[si], "metric": metric,
                                 "estimate": draws[0, si, k], "low95": lo[si, k], "high95": hi[si, k]})
    return rows


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def weak_to_strong_rows(results):
    """Arrival reduction and matched differences, evaluated inside each bootstrap draw."""
    reductions = {}
    rows = []

    def add(model, seed, draws, compared_with, included):
        supported = np.all(np.isfinite(draws))
        lo, hi = np.quantile(draws[1:], [.025, .975]) if supported else (None, None)
        rows.append({
            "model": model, "compared_with": compared_with, "seed": seed, "seeds_included": ",".join(map(str, included)),
            "metric": "reduction_difference" if compared_with else "arrival_reduction",
            "unit": "fraction", "estimate": draws[0] if supported else None, "low95": lo, "high95": hi,
            "status": "resolved" if supported else "unresolved_weak_arrival_denominator",
        })

    for (model, seed), metrics in results.items():
        if seed == "mean":
            continue
        gain = metrics["common_gain"][:, :, 0]
        weak = gain[:, 0]
        lo, hi = np.quantile(weak[1:], [.025, .975])
        reduction = np.full_like(weak, np.nan)
        if not (lo <= 0 <= hi) and np.all(weak != 0):
            reduction = 1 - gain[:, -1] / weak
        reductions[model, seed] = reduction
        add(model, seed, reduction, "", [] if seed == "reference" else [seed])

    for model in (*NAMES, "gdn_fp32"):
        included = [s for s in SEEDS if (model, s) in reductions]
        if included:
            add(model, "mean", np.mean([reductions[model,s] for s in included], axis=0), "", included)
    for model, other in (("B","gdn_fp32"), ("D","gdn_fp32"), ("D","B"), ("transformer","original_gdn")):
        matched = [s for s in SEEDS if (model,s) in reductions and (other,s) in reductions]
        if matched:
            differences = [reductions[model,s] - reductions[other,s] for s in matched]
            for seed, delta in zip(matched, differences):
                add(model, seed, delta, other, [seed])
            add(model, "mean", np.mean(differences, axis=0), other, matched)
    return rows


def plot(path, scores, evidence, partial):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.45))
    for m in NAMES:
        seeds = [s for name, s in scores if name == m and isinstance(s, int)]
        group_key = (m, "mean") if seeds else (m, "reference")
        if group_key not in scores:
            continue
        for ax, field, delay in zip(axes, ("relative_arrival", "common_gain"), (0, 1)):
            y = scores[group_key][field][:, :, delay]
            for s in seeds:
                ax.plot(evidence, scores[m,s][field][0,:,delay], color=COLORS[m], alpha=.17, lw=.75)
            lo, hi = np.quantile(y[1:], [.025, .975], axis=0)
            ax.fill_between(evidence, lo, hi, color=COLORS[m], alpha=.09)
            ax.plot(evidence, y[0], color=COLORS[m], lw=1.8, ls="--" if m == "bayes" else "-",
                    marker="o" if m != "bayes" else "s", markersize=3.5, label=NAMES[m])
    axes[0].set(title="At packet arrival", ylabel="Response relative to the scale-1 arrival")
    axes[1].set(title="8,192 steps later", ylabel="Response along scale-1 Bayes direction")
    for ax in axes:
        ax.set_xlabel("Prior evidence relative to scale 1")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
    axes[1].axhline(0, c=".6", lw=.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8)
    status = "Partial checkpoint panel. " if partial else ""
    fig.text(.5, .005, status+"Thin lines show seeds. Shading gives paired 95% series-bootstrap intervals.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0,.06,1,.85))
    for ext in ("png", "pdf"):
        fig.savefig(path/f"strength_response.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-dir", required=True, type=Path)
    p.add_argument("--predictions", nargs="*", default=[], type=Path, help="One complete NPZ per model and seed")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--allow-partial-models", action="store_true", help="Explicit diagnostic for missing checkpoints, including Bayes alone")
    args = p.parse_args()
    bayes, sxx, hashes = load_reference(args.reference_dir)
    models, provenance = {}, {}
    for path in args.predictions:
        key, delta, meta = load_model(path, hashes)
        if key in models:
            raise ValueError(f"Duplicate model {key}")
        models[key] = delta
        provenance[key] = {"path": str(path), "file_sha256": sha_bytes(path.read_bytes()), **meta}
    partial = not REQUIRED.issubset(models)
    if partial and not args.allow_partial_models:
        raise ValueError(f"Missing checkpoints: {sorted(REQUIRED - models.keys())}. Use --allow-partial-models for a diagnostic.")
    for seed in SEEDS:
        gdn_hashes = {provenance[m,seed]["checkpoint_sha256"] for m in ("original_gdn", *FP32_CONTROLS) if (m,seed) in models}
        if len(gdn_hashes) > 1:
            raise ValueError(f"Native and corrected GDN backbone digests disagree for seed {seed}")
        arithmetic = {tuple(provenance[m,seed][k] for k in ("backend","torch_version","chunk","batch"))
                      for m in FP32_CONTROLS if (m,seed) in models}
        if len(arithmetic) > 1:
            raise ValueError(f"FP32 correction and control execution settings differ for seed {seed}")
    w = weights(N)
    results = {("bayes","reference"): score(bayes, bayes, w)}
    results.update({key: score(v, bayes, w) for key, v in models.items()})
    for m in (*NAMES, "gdn_fp32"):
        keys = [k for k in models if k[0] == m]
        if keys:
            results[m,"mean"] = {metric: np.mean([results[k][metric] for k in keys], axis=0)
                                 for metric in results[keys[0]]}
    evidence = np.median(sxx / sxx[:, BASE:BASE+1], axis=0)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out/"per_strength.csv", tables(results, evidence))
    write_csv(args.out/"arrival_weak_to_strong.csv", weak_to_strong_rows(results))
    contrasts = {}
    for m, other in CONTRASTS:
        matched = [s for s in SEEDS if (m,s) in models and (other,s) in models]
        if matched:
            name = f"{m}_minus_{other}"
            for s in matched:
                contrasts[name,s] = {metric: v - results[other,s][metric] for metric, v in results[m,s].items()}
            contrasts[name,"mean"] = {metric: np.mean([contrasts[name,s][metric] for s in matched], axis=0)
                                      for metric in contrasts[name,matched[0]]}
    interpretations = {f"{m}_minus_{other}": meaning for (m, other), meaning in CONTRASTS.items()}
    rows = tables(contrasts, evidence)
    for row in rows:
        row["comparison"] = interpretations[row["model"]]
    write_csv(args.out/"paired_contrasts.csv", rows)
    plot(args.out, results, evidence, partial)
    manifest = {"status": "partial_model_diagnostic" if partial else "complete", **hashes, "n_series": N,
                "missing_checkpoints": sorted(REQUIRED - models.keys()), "paired_series_bootstrap": BOOTSTRAPS,
                "optional_gdn_fp32_seeds": [s for s in SEEDS if ("gdn_fp32", s) in models],
                "resampling_seed": DRAW_SEED, "interval": "percentile 95%, conditional on fitted model seeds",
                "evidence_axis": "Median series-wise Sxx(s)/Sxx(1)", "delay_unit": "transitions",
                "common_gain": "sum(model delta times Bayes scale-1 delta) / sum(Bayes scale-1 delta squared), by delay",
                "relative_arrival": "common_gain at s divided by common_gain at scale 1, both at arrival. Unresolved if base gain interval covers zero.",
                "response_normalized_mse": "sum((model delta - Bayes delta at s)^2)/sum((Bayes delta at s)^2), by scale and delay",
                "response_rmse": "sqrt(mean((model delta - Bayes delta at s)^2)), by scale and delay",
                "seed_mean": "equal-weight arithmetic average of seed-specific statistics and their corresponding paired resamples",
                "predictions": list(provenance.values())}
    (args.out/"scoring.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    main()
