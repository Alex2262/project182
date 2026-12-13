"""Render the Section 3.4 packet table directly from the matched four-policy scorecard."""
import csv
import json
from pathlib import Path


def render(folder):
    metadata = json.loads((folder / "inputs.json").read_text())
    seeds = ",".join(map(str, metadata["comparison_seeds"]))
    with (folder / "matched_grid_metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    metrics = ("long_short_arrival", "gain_arrival_long", "gain_late_long", "reduction_unit_direction")
    labels = (("base", "Unscheduled GDN"), ("test_coupled", "Coupled at evaluation"),
              ("coupled_train", "Trained coupled"), ("rls", "Trained write decay, no fading"),
              ("bayes", "Bayes"))
    lines = [r"\begin{tabular}{@{}lrrrr@{}}\toprule",
             r" & Long/short & \multicolumn{2}{c}{8k-prefix gain} & Strong/weak\\",
             r"\cmidrule(lr){3-4}",
             r"Schedule & arrival ratio & Arrival & 8k later & reduction\\\midrule"]
    for arm, label in labels:
        bayes = arm == "bayes"
        source = "reference" if bayes else metadata["source"]
        seed = "reference" if bayes else "mean"
        group = [r for r in rows if r["source"] == source and r["model"] == arm and r["seed"] == seed
                 and not r["comparison"] and r["metric"] in metrics]
        if len(group) != len(metrics) or any(r["status"] != "resolved" for r in group):
            raise ValueError(f"Incomplete matched scores for {arm}")
        if not bayes and any(r["seeds_included"] != seeds for r in group):
            raise ValueError(f"Unexpected seed coverage for {arm}")
        values = {r["metric"]: float(r["estimate"]) for r in group}
        ratio, arrival, late, reduction = [values[m] for m in metrics]
        lines.append(fr"{label} & {ratio:.3f} & {arrival:.2f} & {late:.2f} & {reduction*100:.1f}\%\\")
    return "\n".join([*lines, r"\bottomrule\end{tabular}", ""])


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    (root / "tables/schedule_packets.tex").write_text(render(root / "data/schedule_packet_replication"))
