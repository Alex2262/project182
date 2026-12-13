"""Submitted Tables 3 and 6, rescored from the original Berkeley packet predictions."""

import csv
import subprocess
import sys
import tempfile
from pathlib import Path


def tables(root):
    root = Path(root).resolve()
    raw = root / "results/2026-12-12-packets-berkeley-checkpoints/raw"
    with tempfile.TemporaryDirectory() as output:
        # The released scorer validates the checkpoint and protocol identities, uses
        # paired series, and forms the mean long/short ratio from mean aligned responses.
        subprocess.run(
            [sys.executable, str(root / "scripts/score_final_schedule_packets.py"),
             "--raw", str(raw), "--out", output], check=True,
        )
        with (Path(output) / "packet_metrics.csv").open(newline="") as source:
            rows = [r for r in csv.DictReader(source) if not r["comparison"]]

    fields = ("long_short_arrival", "gain_arrival_long", "gain_late_long",
              "reduction_weak_direction")
    values = {(r["source"], r["model"], r["seed"], r["metric"]): float(r["estimate"])
              for r in rows if r["status"] == "resolved" and r["metric"] in fields}
    for r in rows:
        if r["seed"] == "mean" and r["metric"] == "gain_arrival_long":
            expected = "185,186,188" if r["source"] == "archived_v2_schedule" else "185,186,187"
            if r["seeds_included"] != expected:
                raise ValueError(f"Unexpected seeds for {r['model']}: {r['seeds_included']}")

    def cells(source, model, seed):
        ratio, arrival, late, reduction = [values[source, model, seed, k] for k in fields]
        return [f"{ratio:.3f}", f"{arrival:.2f}", f"{late:.2f}", f"{100*reduction:.1f}"]

    arms = (("base", "Unscheduled GDN"), ("test_coupled", "Coupled, frozen model"),
            ("rls", "Trained write decay, no fading"), ("coupled_train", "Trained coupled"))
    schedule = "archived_v2_schedule"
    t3 = [["Forecaster", "Long/short arrival ratio", "8k-prefix gain on arrival",
           "Gain 8k later", "Strong/weak reduction"]]
    entries = [(schedule, arm, "mean", label) for arm, label in arms]
    entries += [("archived", "transformer", "mean", "Transformer"),
                ("reference", "bayes", "reference", "Bayes")]
    for source, model, seed, label in entries:
        ratio, arrival, late, reduction = cells(source, model, seed)
        t3.append([label, ratio, arrival, late, reduction + "%"])

    t6 = [["Metric", "Unscheduled", "Coupled, frozen", "Write decay, no fading", "Trained coupled"]]
    seed_results = [[cells(schedule, arm, seed) for seed in ("185", "186", "188")] for arm, _ in arms]
    for i, label in enumerate(("Long/short arrival ratio", "Gain on arrival", "Gain 8k later",
                               "Strong/weak reduction (%)")):
        t6.append([label] + [" / ".join(result[i] for result in seeds) for seeds in seed_results])
    return {3: t3, 6: t6}
