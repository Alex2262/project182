"""Score a paired, frozen-GDN gate refit on the canonical AR(1) cohort.

Example: python scripts/score_gate_rescue.py results/YYYY-MM-DD-gate-rescue
Evaluation shards are eval/seed{185,186}/{packet,ordinary}/*.npz. Their model
axis is original, A, B, C, D; the remaining packet axes are low/high prior,
original/alternative packet and arrival/+8192. Ordinary queries use 512--64k.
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


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "config/evaluation/ar1_comparison_v1.json"
PRECISION = ROOT / "results/2026-12-06-ar1-equal-length-precision/cpu_references.npz"
SEEDS = (185, 186)
LEVELS = ("weak", "strong")
DELAYS = (0, 8192)
ARMS = ("A", "B", "C", "D")
COLORS = {"native": "#4a535b", "bayes": "#15171b", "A": "#5091b7", "B": "#106a8b",
          "C": "#d38b51", "D": "#9e4b27"}
NAMES = {"native": "Original GDN", "bayes": "Bayes", "A": "A · state / forecast",
         "B": "B · state / change", "C": "C · state + evidence / forecast",
         "D": "D · state + evidence / change"}
FIELDS = ("seed", "model", "domain", "prior", "position", "metric")


def read_protocol():
    config = json.loads(PROTOCOL.read_text())
    with np.load(ROOT / config["reference_source"], allow_pickle=False) as f:
        for key, digest in config["reference_array_sha256"].items():
            raw = np.ascontiguousarray(f[key]).tobytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Canonical reference hash failed for {key}")
        return config, {k: f[k] for k in ("histories", "oracle", "bayes")}


def read_shards(folder, domain, seed, n, reference, arrival, expected, protocols, gate_rows):
    paths = sorted((folder / "eval" / f"seed{seed}" / domain).glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"Missing {domain} evaluation for seed {seed} in {folder}")
    batches = {}
    gate_squares = np.zeros((2, len(ARMS)+1, 4, 2), dtype=np.float64)
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            tag = json.loads(f["protocol"].item())
            if not tag.get("backend") or any(tag.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Stale or inconsistent weights or inputs in {path}")
            if seed in protocols and tag != protocols[seed]:
                raise ValueError(f"Mismatched numeric backend or run configuration for seed {seed}: {path}")
            protocols[seed] = tag
            ids = f["series_ids"]
            if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
                raise ValueError(f"Invalid series IDs: {path}")
            models = ["original", *ARMS]
            np.testing.assert_array_equal(f["models"], models)
            if domain == "ordinary":
                np.testing.assert_array_equal(f["lengths"], reference["histories"])
                cell_shape = (len(reference["histories"]),)
                arrays = {"bayes": f["bayes"], "oracle": f["oracle"]}
                pred = f["pred"]
            else:
                np.testing.assert_array_equal(f["levels"], ["low", "high"])
                np.testing.assert_array_equal(f["branches"], ["original", "alternative"])
                np.testing.assert_array_equal(f["delays"], DELAYS)
                cell_shape = (2, 2, 2)
                arrays = {"bayes": f["bayes"]}
                pred = f["pred_factual"]
                signal = np.asarray(f["signal_rms"], dtype=np.float64)
                change = np.asarray(f["swapped_signal_difference_rms"], dtype=np.float64)
                if signal.shape != (len(ids), 5, 2, 2, 4, 2) or change.shape != (len(ids), 5, 2, 4, 2):
                    raise ValueError(f"Malformed gate-signal traces in {path}")
                if not np.isfinite(signal).all() or not np.isfinite(change).all():
                    raise ValueError(f"Nonfinite gate-signal traces in {path}")
                gate_squares[0] += np.sum(signal**2, axis=(0, 2, 3)) / 4
                gate_squares[1] += np.sum(change**2, axis=(0, 2)) / 2
                swap = f["pred_swap"]
                if swap.shape != (len(ids), len(models), *cell_shape):
                    raise ValueError(f"Invalid swapped forecasts: {path}")
                np.testing.assert_array_equal(pred[:, 0], swap[:, 0], err_msg="Native swap identity")
                arrays.update({a + "_swap": swap[:, j] for j, a in enumerate(models) if j})
            if pred.shape != (len(ids), len(models), *cell_shape):
                raise ValueError(f"Invalid model forecasts: {path}")
            arrays.update({("native" if j == 0 else a): pred[:, j] for j, a in enumerate(models)})
            batches.setdefault("row_ids", []).append(ids)
            for key, value in arrays.items():
                arr = np.asarray(value, dtype=np.float64)
                if arr.shape != (len(ids), *cell_shape) or not np.isfinite(arr).all():
                    raise ValueError(f"Invalid {key} in {path}: {arr.shape}")
                batches.setdefault(key, []).append(arr)
    ids = np.concatenate(batches.pop("row_ids"))
    order = np.argsort(ids)
    np.testing.assert_array_equal(ids[order], np.arange(n), err_msg="Missing or duplicate canonical IDs")
    out = {key: np.concatenate(parts)[order] for key, parts in batches.items()}
    if domain == "ordinary":
        for key in ("oracle", "bayes"):
            np.testing.assert_allclose(out[key], reference[key], rtol=0, atol=1e-12)
    else:
        rms, exchange_rms = np.sqrt(gate_squares / n)
        for j, model in enumerate(("original", *ARMS)):
            for head in range(4):
                for q, gate in enumerate(("forget", "write")):
                    gate_rows.append({"seed": seed, "model": model, "head": head, "gate": gate,
                                      "factual_offset_rms": rms[j, head, q],
                                      "weak_minus_strong_offset_rms": exchange_rms[j, head, q]})
        np.testing.assert_allclose(out["bayes"][..., 0], arrival, rtol=0, atol=5e-8,
                                   err_msg="Packet arrival vs archived AR(1) references")
    return out


def safe_ratio(a, b):
    good = np.isfinite(b) & (np.abs(b) > 1e-20)
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=good)


def packet_metrics(data, seed, w):
    """Subtract packet forecasts within each series first; retain precision across differences."""
    delta = {m: arr[:, :, 1] - arr[:, :, 0] for m, arr in data.items()}
    target = delta["bayes"]
    n = target.shape[0]

    def mean(v):
        return (w @ v.reshape(n, -1)).reshape((len(w),) + v.shape[1:])

    energy = mean(target**2)
    if np.any(energy <= 0):
        raise ValueError("Undefined Bayes packet response")
    out = {}
    for model, pred in delta.items():
        agree = mean(pred * target)
        err = mean((pred - target)**2)
        by_del = {"gain": agree / energy, "response_mse": err, "relative_response_mse": err / energy,
                  "forecast_mse_vs_bayes": mean(((data[model] - data["bayes"])**2).mean(axis=2))}
        for metric, val in by_del.items():
            for h, level in enumerate(LEVELS):
                for j, delay in enumerate(DELAYS):
                    out[seed, model, "packet", level, delay, metric] = val[:, h, j]
        # Both priors are projected onto the weak-prior Bayes contrast.
        ratio = safe_ratio(mean(pred[:, 1] * target[:, 0]), agree[:, 0])
        # Near a vanished late response the denominator can cross zero under
        # row resampling. In that case a finite percentile interval for a ratio
        # is misleading; the two absolute responses still have defined scores.
        lo_den, hi_den = np.percentile(agree[1:, 0], [2.5, 97.5], axis=0)
        ratio[:, (lo_den <= 0) & (hi_den >= 0)] = np.nan
        for j, delay in enumerate(DELAYS):
            out[seed, model, "packet", "strong/weak", delay, "attenuation_ratio"] = ratio[:, j]
            out[seed, model, "packet", "both", delay, "relative_response_mse"] = (
                by_del["relative_response_mse"][:, :, j].mean(axis=1))
            out[seed, model, "packet", "both", delay, "response_mse"] = err[:, :, j].mean(axis=1)
            out[seed, model, "packet", "both", delay, "forecast_mse_vs_bayes"] = (
                by_del["forecast_mse_vs_bayes"][:, :, j].mean(axis=1))
    return out


def ordinary_metrics(data, seed, w, histories):
    target = data["oracle"]
    out = {}
    for model in ("bayes", "native", *ARMS):
        score = w @ (data[model] - target)**2
        for j, length in enumerate(histories):
            out[seed, model, "ordinary", "", int(length), "oracle_mse"] = score[:, j]
    return out


def row(k, values):
    if not np.isfinite(values[0]):
        return dict(zip(FIELDS, k), estimate=None, lo95=None, hi95=None)
    lo, hi = np.nanpercentile(values[1:], [2.5, 97.5])
    return dict(zip(FIELDS, k), estimate=float(values[0]), lo95=float(lo), hi95=float(hi))


def csvwrite(path, rows):
    with path.open("w", newline="") as fd:
        writer = csv.DictWriter(fd, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def native_arrival_crosscheck(package, seed):
    """Independent FP32 first-16 replay; report errors in forecast and packet units."""
    root = ROOT / "results/overnight-2026-12-07/gate_parameters/layer_transport/matching_fp32"
    archived = []
    ids = None
    for branch in ("original", "alternative"):
        with np.load(root / f"precision_{branch}_original_{seed}_n16.npz", allow_pickle=False) as f:
            if ids is not None:
                np.testing.assert_array_equal(ids, f["series_id"])
            ids = f["series_id"]
            archived.append(np.stack([f["forecast.8704.low"], f["forecast.8704.high"]], axis=1))
    old = np.stack(archived, axis=2)
    actual = package["native"][ids, ..., 0]
    bayes = package["bayes"][ids, ..., 0]
    error = actual - old
    delta_error = error[:, :, 1] - error[:, :, 0]
    bayes_delta = bayes[:, :, 1] - bayes[:, :, 0]
    return {"matched_series": len(ids), "forecast_rms_difference": float(np.mean(error**2)**.5),
            "forecast_max_abs_difference": float(abs(error).max()),
            "packet_rms_difference_as_fraction_of_bayes_response_rms": float(
                (np.mean(delta_error**2) / np.mean(bayes_delta**2))**.5)}


def plotted_style(ax):
    ax.grid(axis="y", color="#dce2e3", linewidth=.65, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def save(out, fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def packet_plot(out, scores, n):
    """Shared rows and error bars; arrival/later panels have their own scale."""
    for metric, ylabel, name in (
        ("gain", "Response relative to Bayes", "packet_response"),
        ("relative_response_mse", "Squared response error / Bayesian response energy", "packet_error"),
    ):
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.8), sharey="row", layout="constrained")
        order = ["native", *ARMS, "bayes"]
        for j, delay in enumerate(DELAYS):
            for i, seed in enumerate(SEEDS):
                ax = axes[j, i]
                target = 1 if metric == "gain" else 0
                ax.axhline(target, color="#343a40", lw=.85, ls="--", zorder=1)
                for h, (label, dx, color, marker) in enumerate(
                    (("Weak prior", -.12, "#10776a", "o"), ("Strong prior", .12, "#bd5833", "s"))):
                    vals = np.array([scores[seed, m, "packet", LEVELS[h], delay, metric] for m in order])
                    lo, hi = np.percentile(vals[:, 1:], [2.5, 97.5], axis=1)
                    pos = np.arange(len(vals)) + dx
                    ax.vlines(pos, lo, hi, color=color, lw=1.6)
                    ax.scatter(pos, vals[:, 0], s=30, c=color, marker=marker, label=label, zorder=3)
                if metric != "gain":
                    ax.set_yscale("symlog", linthresh=.1)
                ax.set_xticks(range(len(order)), ["Original", *ARMS, "Bayes"])
                ax.set_title(f"Seed {seed}   ·   " + ("Packet arrival" if j == 0 else "8,192 observations later"),
                             fontsize=12, loc="left")
                if i == 0:
                    ax.set_ylabel(ylabel)
                plotted_style(ax)
        axes[0, 0].legend(frameon=False, fontsize=8)
        fig.suptitle("How strongly does the update follow Bayes?" if metric == "gain"
                     else "Does each series respond by the amount Bayes predicts?", fontsize=17)
        axes[1, 0].set_xlabel(f"A/B use the state read; C/D also use prior evidence.\nA/C fit forecasts; B/D fit packet changes.")
        axes[1, 1].set_xlabel(f"{n:,} matched series · paired 95% bootstrap intervals\n"
                              + ("Bayes = 1; zero means no aligned response." if metric == "gain"
                                 else "Bayes = 0; zero response = 1. Symmetric log scale."))
        save(out, fig, name)


def ordinary_plot(out, scores, n, histories):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True, layout="constrained")
    for i, seed in enumerate(SEEDS):
        ax = axes[i]
        for model in ("native", *ARMS, "bayes"):
            vals = np.array([scores[seed, model, "ordinary", "", int(h), "oracle_mse"] for h in histories])
            low, high = np.percentile(vals[:, 1:], [2.5, 97.5], axis=1)
            color = COLORS[model]
            ax.fill_between(histories, low, high, color=color, alpha=.065, linewidth=0)
            ax.plot(histories, vals[:, 0], color=color, marker="." if model == "bayes" else "o",
                    ms=3.5, ls={"bayes":":", "native":"--", "A":"--", "C":"--"}.get(model, "-"),
                    lw=1.8, label=NAMES[model])
        ax.set(xscale="log", yscale="log", xlabel="Observed history", title=f"Training seed {seed}")
        ax.set_xticks(histories, ["512", "1k", "2k", "4k", "8k", "16k", "32k", "64k"])
        ax.minorticks_off()
        plotted_style(ax)
    axes[0].set_ylabel("MSE against the true conditional mean")
    fig.suptitle(f"Ordinary one-step forecasts · {n:,} shared series", fontsize=16)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    save(out, fig, "ordinary_forecasts")


def swap_plot(out, scores, n):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7), layout="constrained")
    for ax, delay in zip(axes, DELAYS):
        ax.axhline(0, ls="--", lw=.9, color=".35")
        for i, seed in enumerate(SEEDS):
            contrasts = np.array([
                scores[seed, a + "_swap", "packet", "both", delay, "relative_response_mse"]
                - scores[seed, a, "packet", "both", delay, "relative_response_mse"] for a in ARMS])
            x = np.arange(4) + (-.10 if i == 0 else .10)
            low, high = np.percentile(contrasts[:, 1:], [2.5, 97.5], axis=1)
            col = ("#007667", "#aa4126")[i]
            ax.vlines(x, low, high, color=col, lw=1.6)
            ax.scatter(x, contrasts[:, 0], color=col, marker=("o", "^")[i], s=36, label=f"Seed {seed}")
        ax.set_xticks(range(4), ARMS)
        ax.set(title="Packet arrival" if delay == 0 else "8,192 observations later", xlabel="Gate fit")
        plotted_style(ax)
    axes[0].set_ylabel("Response-error increase under signal swap")
    axes[0].legend(frameon=False)
    fig.suptitle("Does the learned signal belong to this history?", fontsize=16)
    axes[0].set_xlabel("A/B use the state read; C/D also use prior evidence.")
    axes[1].set_xlabel(f"{n:,} paired series · positive means factual signals performed better")
    save(out, fig, "signal_swap")


def write_scorecard(out, scores, n, histories, study):
    lines = ["# Final-layer gate refits", "",
             f"Each estimate uses all {n:,} paired canonical validation series. "
             "Original is the frozen GDN. A and B use the existing memory read, and C and D also receive observed evidence strength. "
             "A and C fit forecast levels, while B and D fit changes between packet alternatives.", "",
             "Packet gain is the through-origin slope of the model’s induced changes on Bayes’s changes across series. "
             "Bayes has gain one. A zero slope means little response along the Bayesian direction. "
             "Squared response error also counts individual-series discrepancies orthogonal to this direction.", ""]
    for seed in SEEDS:
        lines += [f"## Seed {seed}", "",
            "| Model | Arrival gain, weak / strong | 8k-later gain, weak / strong | Strong/weak response ratio at arrival | Packet response error, arrival / later | Ordinary 512 MSE | Ordinary 64k MSE |",
            "|---|---:|---:|---:|---:|---:|---:|"]
        for model in ("native", *ARMS, "bayes"):
            gains = []
            for delay in DELAYS:
                g = [scores[seed, model, "packet", l, delay, "gain"][0] for l in LEVELS]
                gains.append(f"{g[0]:.3g} / {g[1]:.3g}")
            e = [scores[seed, model, "packet", "both", d, "relative_response_mse"][0] for d in DELAYS]
            m = [scores[seed, model, "ordinary", "", int(h), "oracle_mse"][0] for h in (histories[0], histories[-1])]
            ratio = scores[seed, model, "packet", "strong/weak", 0, "attenuation_ratio"][0]
            ratio_text = f"{ratio:.3g}" if np.isfinite(ratio) else "unresolved"
            lines.append(f"| {NAMES[model]} | {gains[0]} | {gains[1]} | {ratio_text} | {e[0]:.3g} / {e[1]:.3g} | {m[0]:.3g} | {m[1]:.3g} |")
        lines += ["", "| Swap minus factual response error | Arrival [95% interval] | 8k later [95% interval] |",
                  "|---|---:|---:|"]
        for a in ARMS:
            pairs = []
            for d in DELAYS:
                key = ("packet", "both", d, "relative_response_mse")
                impact = scores[seed, a + "_swap", *key] - scores[seed, a, *key]
                lo, hi = np.percentile(impact[1:], [2.5, 97.5])
                pairs.append(f"{impact[0]:.3g} [{lo:.3g}, {hi:.3g}]")
            lines.append(f"| {NAMES[a]} | {pairs[0]} | {pairs[1]} |")
        lines.append("")
    lines += ["Packet response error divides squared error by Bayesian response energy within each prior-strength group, "
              "then weights the groups equally. A predictor whose response is zero has error one. The strong/weak ratio projects both "
              "responses along the same weak-prior Bayesian direction. An unresolved ratio has an uncertain denominator. "
              "Positive swap effects favor the recipient’s own signal. Intervals resample whole series, conditional on the fitted seeds. "
              "Ordinary MSE is scored against the true conditional mean. Bayes’s ordinary error is nonzero because it estimates the coefficient from observations.", "",
              "[Packet response](packet_response.png) · [Packet error](packet_error.png) · [Ordinary forecasts](ordinary_forecasts.png) · [Signal swap](signal_swap.png) · [All estimates](scores.csv) · [Paired differences](paired_error_reductions.csv) · [Four-cell interaction](factorial_interaction.csv) · [Gate offsets](signal_offsets.csv)",
              "", f"To reproduce the tables and figures, run `python scripts/score_gate_rescue.py {out} --study {study}` from the repository root. "
              "The scorer validates the final fit hashes, evaluation method, canonical ordinary references, both packet references and all series IDs before pairing the forecasts."]
    (out / "scorecard.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--study", type=Path, help="Source of verified references and frozen fit files; defaults to folder")
    args = parser.parse_args()
    out = args.folder
    study = args.study or out
    config, ref = read_protocol()
    n = config["series_count"]
    histories = ref["histories"]
    with np.load(PRECISION, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["series_id"], np.arange(n))
        arrival = np.stack([f["bayes_original"], f["bayes_alternative"]], axis=-1)
    # Use the identical bootstrap row draws for every arm, seed, baseline and endpoint.
    rng = np.random.default_rng(93120741)
    w = np.vstack([np.ones((1, n)), rng.multinomial(n, np.full(n, 1/n), size=2000)]) / n
    scores = {}
    record = json.loads((study / "data_verification.json").read_text())["eval"]["manifest"]
    with np.load(study / "packet_bayes_reference.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["levels"], ["low", "high", "natural"])
        np.testing.assert_array_equal(f["branches"], ["original", "alternative"])
        np.testing.assert_array_equal(f["times"], [8704, 16896])
        references = f["bayes"]
        if hashlib.sha256(np.ascontiguousarray(references).tobytes()).hexdigest() != record["packet_references_sha256"]:
            raise ValueError("Packet targets differ from the verified generation manifest")
        expected_packet = references[:, :2]
    checkpoints = json.loads((ROOT / "results/overnight-2026-12-07/native_staging.json").read_text())["checkpoints"]
    protocols = {}
    gate_rows = []
    checks = {}
    packet_target = None
    for seed in SEEDS:
        fits = study / "fits" / f"s{seed}"
        done = json.loads((fits / "complete.json").read_text())
        if not done["completed"] or set(done["selected_epochs"]) != set(ARMS):
            raise ValueError(f"Incomplete fit selection for seed {seed}")
        original_sha = next(c["sha256"] for c in checkpoints if c["seed"] == seed and c["arm"] == "original_gdn")
        expected = {"seed": seed, "original_checkpoint_sha256": original_sha,
                    "data": record["ordinary_fp32_sha256"], "packets": record["packet_references_sha256"],
                    "prefixes": record["prefix_sha256"],
                    "fits_sha256": [hashlib.sha256((fits / (a + ".pt")).read_bytes()).hexdigest() for a in ARMS]}
        package = read_shards(out, "packet", seed, n, ref, arrival, expected, protocols, gate_rows)
        np.testing.assert_allclose(package["bayes"], expected_packet, atol=1e-12, rtol=0)
        if packet_target is not None:
            np.testing.assert_array_equal(package["bayes"], packet_target)
        packet_target = package["bayes"]
        checks[str(seed)] = native_arrival_crosscheck(package, seed)
        scores.update(packet_metrics(package, seed, w))
        ordinary = read_shards(out, "ordinary", seed, n, ref, arrival, expected, protocols, gate_rows)
        scores.update(ordinary_metrics(ordinary, seed, w, histories))
    if len({p["backend"] for p in protocols.values()}) != 1:
        raise ValueError("The two fitted seeds used different evaluation backends")
    rows = [row(k, v) for k, v in scores.items()]
    csvwrite(out / "scores.csv", rows)
    csvwrite(out / "signal_offsets.csv", gate_rows)
    pairs = [(a + "_swap", a) for a in ARMS] + [("A", "B"), ("C", "D"), ("A", "C"),
                                                  ("B", "D")] + [("native", a) for a in ARMS]
    contrasts = []
    for base, fit in pairs:
        for k, v in scores.items():
            seed, model, domain, prior, position, metric = k
            key = (seed, fit, domain, prior, position, metric)
            if model != base or key not in scores or metric not in ("relative_response_mse", "forecast_mse_vs_bayes", "oracle_mse"):
                continue
            r = row(k, v - scores[key])
            del r["model"]
            contrasts.append(dict(reference=base, comparator=fit, **r))
    csvwrite(out / "paired_error_reductions.csv", contrasts)
    # A–B and C–D separately test the loss refit. This paired interaction tests
    # whether that benefit changes when causal evidence strength is available.
    factorial = []
    for key, state_forecast in scores.items():
        seed, model, domain, prior, position, metric = key
        if model != "A" or metric not in ("relative_response_mse", "forecast_mse_vs_bayes", "oracle_mse"):
            continue
        endpoint = (domain, prior, position, metric)
        state_benefit = state_forecast - scores[seed, "B", *endpoint]
        evidence_benefit = scores[seed, "C", *endpoint] - scores[seed, "D", *endpoint]
        effect = state_benefit - evidence_benefit
        r = row(key, effect)
        del r["model"]
        factorial.append(dict(contrast="(A-B)-(C-D)", **r))
    csvwrite(out / "factorial_interaction.csv", factorial)

    packet_plot(out, scores, n)
    ordinary_plot(out, scores, n, histories)
    swap_plot(out, scores, n)
    write_scorecard(out, scores, n, histories, study)
    (out / "scoring_verification.json").write_text(json.dumps({
        "rows_per_seed": n, "canonical_reference_sha256": config["reference_array_sha256"],
        "matched_evaluation_protocols": protocols, "native_arrival_fp32_crosscheck": checks,
        "uncertainty": "2,000 whole-series bootstrap draws, paired across cells and conditional on the two training seeds",
        "score": "Bayesian packet targets are analytic on the recipient's observed path; ordinary MSE is against the true coefficient times the latest observation",
    }, indent=2) + "\n")
    print(f"Scored {len(rows)} estimates on {n} matched canonical series per training seed.")


if __name__ == "__main__":
    main()
