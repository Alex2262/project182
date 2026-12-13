"""Plot matched full-scale schedule comparisons alongside the Transformer and Bayes."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parents[1] / "results/2026-12-12-final-schedule-packets"
ARMS = ("base", "test_coupled", "coupled_train", "rls", "transformer")
LABELS = ("GDN", "Coupled at test", "Trained coupled", "Trained write decay, no fading", "Transformer")
METRICS = (("long_short_arrival", "Long / short prefix", 1),
           ("gain_arrival_long", "Arrival gain", 1),
           ("gain_late_long", "Gain after 8k", 1),
           ("reduction_unit_direction", "Strong-prior reduction (%)", 100))


def make_figure(metric_file, directory):
    with metric_file.open() as f:
        rows = [r for r in csv.DictReader(f) if not r["comparison"]]
    groups = {r["source"] for r in rows if r["source"].startswith("independent_replication/")}
    if len(groups) != 1:
        raise ValueError("Supply exactly one independent replication batch")
    group = groups.pop()
    records = {(r["source"], r["model"], r["metric"], r["seed"]): r for r in rows}
    cells = {records[group, arm, METRICS[0][0], "mean"]["seeds_included"] for arm in ARMS[:-1]}
    if len(cells) != 1 or cells.pop() not in ("185,186", "185,186,188"):
        raise ValueError("Plot the matched grid: all GDN policies need the same training seeds")
    xs = np.arange(len(ARMS))[::-1]
    fig, axes = plt.subplots(1, 4, figsize=(11.4, 2.95), sharey=True)
    for ax, (metric, title, factor) in zip(axes, METRICS):
        target = float(records["reference", "bayes", metric, "reference"]["estimate"]) * factor
        ax.axvline(target, color="#2E3438", lw=1.3, ls="--", zorder=1)
        for y, arm in zip(xs, ARMS):
            family = "archived" if arm == "transformer" else group
            mean = records[family, arm, metric, "mean"]
            seeds = tuple(map(int, mean["seeds_included"].split(",")))
            if arm == "transformer" and seeds != (185, 186, 187):
                raise ValueError(f"Missing training seeds in {family}/{arm}")
            if mean["status"] != "resolved":
                raise ValueError(f"Unresolved mean for {family}/{arm}/{metric}")
            for offset, seed in zip(np.linspace(-.15, .15, len(seeds)), seeds):
                row = records[family, arm, metric, str(seed)]
                if row["status"] != "resolved":
                    raise ValueError(f"Unresolved seed for {family}/{arm}/{metric}/{seed}")
                ax.scatter(float(row["estimate"]) * factor, y+offset, s=17,
                           facecolor="#90A6B7", edgecolor="white", lw=.3, zorder=2)
            ax.scatter(float(mean["estimate"]) * factor, y, color="#174C72", marker="D", s=29, zorder=3)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(-.5, len(ARMS)-.5)
        ax.grid(axis="x", color="#E4E8EB", lw=.7, zorder=0)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="both", length=0, labelsize=9)
        ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=4))
    axes[0].set_yticks(xs, LABELS)
    fig.text(.50, .04, "Dots show individual seeds. Diamonds show the pooled estimate. "
             "Dashed lines give the Bayesian reference.", ha="center", fontsize=9)
    fig.subplots_adjust(left=.205, right=.99, top=.87, bottom=.20, wspace=.24)
    directory.mkdir(exist_ok=True, parents=True)
    for extension in ("pdf", "png"):
        fig.savefig(directory / ("packet_comparison." + extension), dpi=175, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=OUT / "matched_grid_metrics.csv")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    make_figure(args.metrics, args.out)
