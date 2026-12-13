"""Regenerate the seven numbered tables in the submitted report as CSV files."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from packet_tables import tables as packet_tables
from settings_table import rows as settings_rows


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def select(rows, **criteria):
    found = [r for r in rows if all(r[k] == str(v) for k, v in criteria.items())]
    if len(found) != 1:
        raise ValueError(f"Expected one row for {criteria}, found {len(found)}")
    return found[0]


def adaptation_table(data):
    scores = read_csv(data / "adaptation_context.csv")
    def endpoint(condition):
        return 1e5 * np.mean([
            float(select(scores, condition=condition, seed=seed, history=65536)["oracle_mse"])
            for seed in (185, 186, 188)
        ])
    rows = [["Fine-tuning history", "Updates", "Full model (MSE × 1e5)", "Keys and decay (MSE × 1e5)"]]
    for history, updates, key in [(8192, 250, "8k_250"), (4096, 1000, "l4096"),
                                  (8192, 1000, "l8192"), (16384, 1000, "l16384")]:
        rows.append([history, updates, f"{endpoint('full_' + key):.2f}", f"{endpoint('key_alpha_' + key):.2f}"])
    # Verify the two same-cohort baselines printed in the caption.
    assert [f"{endpoint(k):.2f}" for k in ("original", "gdn4k")] == ["43.65", "11.08"]
    return rows


def recency_table(data):
    by_model = {"gdn": [], "transformer": []}
    with np.load(data / "recency_arrays.npz", allow_pickle=False) as z:
        assert z["histories"][-1] == 65536
        x = z["ewls_64k"].astype(float) - z["bayes"][:, -1]
        n = len(x)
        assert n == 2048 and set(z["seeds"]) == {185, 186}
        for prediction, model in zip(z["prediction"], z["models"]):
            y = prediction[:, -1].astype(float) - z["bayes"][:, -1]
            residual = np.empty_like(y)
            left, right = slice(0, n // 2), slice(n // 2, n)
            for fit, held_out in [(left, right), (right, left)]:
                slope = (x[fit] @ y[fit]) / (x[fit] @ x[fit])
                residual[held_out] = y[held_out] - slope * x[held_out]
            by_model[str(model)].append(100 * (1 - (residual @ residual) / (y @ y)))
    rows = [["Model", "Minimum across seeds (%)", "Maximum across seeds (%)"]]
    for model, values in by_model.items():
        assert len(values) == 2
        precision = 1 if model == "gdn" else 2
        rows.append([model, f"{min(values):.{precision}f}", f"{max(values):.{precision}f}"])
    return rows


def gate_table(data):
    gate = read_csv(data / "gate.csv")
    probe = json.loads((data / "probe.json").read_text())["per_seed"]
    seeds = (185, 186)
    rows = [["Measurement", "Condition", "Minimum across seeds (%)", "Maximum across seeds (%)"]]
    def add(measurement, condition, values):
        rows.append([measurement, condition, f"{min(values):.1f}", f"{max(values):.1f}"])
    for model, label in [("native", "Original gates (FP32)"), ("B", "Current-key read"),
                         ("D", "Read plus evidence strength")]:
        ratios = [float(select(gate, seed=s, model=model, domain="packet", prior="strong/weak",
                               position=0, metric="attenuation_ratio")["estimate"]) for s in seeds]
        add("Packet response reduction", label, [100 * (1 - r) for r in ratios])
    for key, label in [("current_key_read", "Current-key read"), ("fixed_key_read", "Fixed alternative read")]:
        add("Strong/weak classification", label,
            [100 * probe[str(s)][key]["single_history_balanced_accuracy"] for s in seeds])
    mse = {}
    with np.load(data / "ordinary_reference.npz") as ref:
        assert ref["histories"][-1] == 65536
        for path in sorted((data / "rich_feedback/predictions").glob("*.npz")):
            with np.load(path) as pred:
                meta = json.loads(pred["metadata"].item())
                np.testing.assert_array_equal(ref["histories"], pred["histories"])
                np.testing.assert_array_equal(pred["series_ids"], np.arange(2048))
                delta = pred["ordinary"][:, -1].astype(float) - ref["oracle"][:, -1]
                mse[int(meta["seed"]), meta["model"]] = np.mean(delta**2)
    add("64k error increase", "Richer read vs. token only",
        [100 * (mse[s, "same_memory"] / mse[s, "token_only"] - 1) for s in seeds])
    return rows


def control_table(data):
    gradient = read_csv(data / "gradient.csv")
    decay = read_csv(data / "decay_full_scale/metrics.csv")
    rows = [["Metric", "Condition", "Seed 185", "Seed 186", "Seed 188"]]
    seeds = (185, 186, 188)
    for condition, label in [("reset", "Reset every 512"), ("detach", "Carry, detach every 512"),
                             ("full", "Full 16k gradients")]:
        vals = [float(select(gradient, condition=condition, history=65536, seed=s,
                             cohort_seed=93090003)["mse"]) * 1e4 for s in seeds]
        rows.append(["64k MSE × 1e4", label, *[f"{v:.3g}" for v in vals]])
    def mse(seed, section, model, condition):
        return float(select(decay, section=section, model=model, condition=condition, seed=seed,
                            cohort="ar1_comparison_v1", history=65536)["mse"])
    for short, label, places in [("coupled_train", "Trained coupled schedule", 3),
                                 ("rls", "Trained write decay, no fading", 3),
                                 ("split", "Trained write decay only", 2),
                                 ("alpha1_only", "Trained no fading only", 2),
                                 ("learned2", "Trained learned exponent", 3)]:
        ratios = [mse(s, "B", "trained_" + short, "trained_schedule") /
                  mse(s, "B", "trained_base", "trained_schedule") for s in seeds]
        rows.append(["64k MSE / paired baseline", label, *[f"{v:.{places}f}" for v in ratios]])
    frozen = [mse(s, "A", "base_alex", "coupled_eq") / mse(s, "A", "base_alex", "baseline") for s in seeds]
    rows.append(["64k MSE / paired baseline", "Frozen coupled schedule", *[f"{v:.3f}" for v in frozen]])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.repo_root.resolve()
    data = root / "reproduce/v2/data"
    tables = {1: adaptation_table(data), 2: recency_table(data), 4: gate_table(data),
              5: settings_rows(root), 7: control_table(data), **packet_tables(root)}
    assert set(tables) == set(range(1, 8))
    args.output.mkdir(parents=True, exist_ok=True)
    for no, rows in sorted(tables.items()):
        path = args.output / f"table-{no}.csv"
        with path.open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
        print(path)


if __name__ == "__main__":
    main()
