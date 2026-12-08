"""Generate Plots 1-4 from saved H1+H2 CSV metrics under results/2026-12-h1-coupled-eq/."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_main_curve(dev_df: pd.DataFrame, conf_df: pd.DataFrame, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, df, title in [
        (axes[0], dev_df, "Dev Cohort (seed 777, 128 series)"),
        (axes[1], conf_df, "Untouched Confirmation (seed 991205, 256 series)"),
    ]:
        if df.empty:
            continue
        bayes = df.groupby("history")["bayes_mse"].mean()
        ax.loglog(bayes.index, bayes.values, "k--", label="Bayes", linewidth=2)
        for arm, label, color in [
            ("baseline", "baseline", "#d62728"),
            ("beta_only", "beta_only", "#ff7f0e"),
            ("beta_alpha1", "beta_alpha1", "#9467bd"),
            ("coupled_eq", "coupled_eq (H1)", "#1f77b4"),
        ]:
            if arm != "baseline" and "scope" in df.columns and (df["arm"] == arm).any():
                # Use locked config on dev if multiple configs exist
                sub = df[df["arm"] == arm]
                if len(sub["turn_on"].unique()) > 1:
                    sub = sub[(sub["turn_on"] == 64) & (sub["exponent"] == 1.0) & (sub["scope"] == "all_heads")]
            else:
                sub = df[df["arm"] == arm]
            if sub.empty:
                continue
            grp = sub.groupby(["history", "seed"])["oracle_mse"].mean().unstack("seed")
            mean = grp.mean(axis=1)
            ax.loglog(mean.index, mean.values, "-o", color=color, label=label, linewidth=2)
            ax.fill_between(mean.index, grp.min(axis=1).values, grp.max(axis=1).values, color=color, alpha=0.15)
        ax.set_xlabel("Evaluation History (t)")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("Oracle MSE vs a*y_t")
    fig.tight_layout()
    fig.savefig(out_dir / "plot1_main_curve.png", dpi=200)
    fig.savefig(out_dir / "plot1_main_curve.pdf")
    plt.close(fig)


def plot_mechanism(norms_df: pd.DataFrame, out_dir: Path):
    if norms_df.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
    for col, (is_slow, htitle) in enumerate([(True, "Slow Heads"), (False, "Fast Heads")]):
        sub = norms_df[norms_df["is_slow"] == is_slow]
        for row, (metric, ylabel) in enumerate([
            ("state_frobenius_norm", "Mean ||S_t||_F"),
            ("readout_norm", "Mean ||S_t q_t||_2"),
        ]):
            ax = axes[row, col]
            for arm, color in [
                ("baseline", "#d62728"),
                ("beta_only", "#ff7f0e"),
                ("beta_alpha1", "#9467bd"),
                ("coupled_eq", "#1f77b4"),
            ]:
                s = sub[sub["arm"] == arm].groupby("history")[metric].mean()
                if not s.empty:
                    ax.loglog(s.index, s.values, "-o", color=color, label=arm, linewidth=2)
            ax.set_title(f"{htitle}: {ylabel}")
            ax.set_ylabel(ylabel)
            if row == 1:
                ax.set_xlabel("Evaluation History (t)")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "plot2_mechanism_norms.png", dpi=200)
    fig.savefig(out_dir / "plot2_mechanism_norms.pdf")
    plt.close(fig)


def plot_ablation(dev_df: pd.DataFrame, out_dir: Path):
    sub = dev_df[dev_df["arm"] == "coupled_eq"]
    if sub.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, scope in zip(axes, ["slow_heads_only", "all_heads"]):
        s = sub[(sub["scope"] == scope) & (sub["exponent"] == 1.0)]
        base = dev_df[dev_df["arm"] == "baseline"].groupby("history")["oracle_mse"].mean()
        ax.loglog(base.index, base.values, "k:", label="baseline", linewidth=2)
        for t0, color in [(64, "#2ca02c"), (128, "#1f77b4"), (256, "#9467bd")]:
            g = s[s["turn_on"] == t0].groupby("history")["oracle_mse"].mean()
            if not g.empty:
                ax.loglog(g.index, g.values, "-o", color=color, label=f"coupled_eq T0={t0}", linewidth=2)
        ax.set_title(f"coupled_eq (p=1.0, {scope})")
        ax.set_xlabel("Evaluation History (t)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("Oracle MSE vs a*y_t")
    fig.tight_layout()
    fig.savefig(out_dir / "plot3_ablation.png", dpi=200)
    fig.savefig(out_dir / "plot3_ablation.pdf")
    plt.close(fig)


def plot_h2(pert_df: pd.DataFrame, reg_df: pd.DataFrame, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    if not pert_df.empty:
        ax = axes[0]
        piv = pert_df.groupby(["band", "arm"])["aligned_gain"].mean().unstack("arm")
        piv = piv.reindex(["oldest_768_1023", "recent_1_256"])
        piv.plot(kind="bar", ax=ax, color=["#d62728", "#1f77b4"])
        ax.axhline(1.0, color="k", linestyle="--", linewidth=1.5, label="Bayes target (1.0)")
        ax.set_title("H2a: Bayes-Aligned Perturbation Gain (t=1024)")
        ax.set_ylabel("Aligned Gain (1.0 = Bayes)")
        ax.set_xticklabels(["Oldest (768-1023)", "Recent (1-256)"], rotation=0)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()

    if not reg_df.empty:
        ax = axes[1]
        for arm, color in [("baseline", "#d62728"), ("beta_only", "#ff7f0e"), ("coupled_eq", "#1f77b4")]:
            s = reg_df[reg_df["arm"] == arm].groupby("history")["oracle_mse"].mean()
            ax.semilogy(s.index, s.values, "-o", color=color, label=arm, linewidth=2)
        ax.axvline(1024, color="k", linestyle="--", linewidth=1.5, label="Regime switch (t=1024)")
        ax.set_title("H2b: Regime-Shift Stability-Plasticity Trade-off")
        ax.set_xlabel("Evaluation History (t)")
        ax.set_ylabel("Oracle MSE vs a_t * y_t")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "plot4_h2_perturbation_and_regime.png", dpi=200)
    fig.savefig(out_dir / "plot4_h2_perturbation_and_regime.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results/2026-12-h1-coupled-eq"))
    args = parser.parse_args()
    out = args.results_dir
    out.mkdir(parents=True, exist_ok=True)
    dev_df = pd.read_csv(out / "phase1b_dev.csv") if (out / "phase1b_dev.csv").exists() else pd.DataFrame()
    conf_df = pd.read_csv(out / "phase1b_confirmation.csv") if (out / "phase1b_confirmation.csv").exists() else pd.DataFrame()
    norms_df = pd.read_csv(out / "phase1a_norms.csv") if (out / "phase1a_norms.csv").exists() else pd.DataFrame()
    pert_df = pd.read_csv(out / "h2a_perturbation_gain.csv") if (out / "h2a_perturbation_gain.csv").exists() else pd.DataFrame()
    reg_df = pd.read_csv(out / "h2b_regime_shift.csv") if (out / "h2b_regime_shift.csv").exists() else pd.DataFrame()
    plot_main_curve(dev_df, conf_df, out)
    plot_mechanism(norms_df, out)
    plot_ablation(dev_df, out)
    plot_h2(pert_df, reg_df, out)
    print(f"Plots written to {out}")


if __name__ == "__main__":
    main()
