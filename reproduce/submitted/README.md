# Reproduce the submitted report

The repository-root commands on the report's last page are the shortest path from a checkout to the figures and tables. Install NumPy and Matplotlib with `python -m pip install -r reproduce/v2/requirements.txt`, then run `python reproduce_figures.py` and `python verify_results.py`. Both accept `--output DIR`. Defaults are `outputs/submitted/figures/` and `outputs/submitted/`, respectively. A [compact download](https://github.com/Alex2262/project182/releases/download/submitted-paper-2026-12-12/submitted-reproduction.zip) contains both commands and their inputs.

| What you want to check | Where to look |
| --- | --- |
| Figures 1–5 as printed | [Plots, source measurements, and figure-by-figure instructions](FIGURES.md). Each regenerated plot was checked against its embedded drawing in the submitted PDF. |
| Tables 1–7 | [Browse the CSVs](tables/) or [trace the calculations to their inputs](TABLES.md). Tables 3 and 6 use the packet predictions from the original Berkeley checkpoints. |
| From a saved model to new predictions | [Checkpoint downloads, coverage, loading instructions, and checksums](CHECKPOINTS.md). |
| Chronos-Bolt-mini zero-shot comparison (§4.1) | [Original forecast scores, estimator, and evaluation scripts](chronos/README.md). |
| Small-model evidence counter (§4.5) | [Training code, recorded scores, and frozen-model comparison](toy/README.md). |

The main validation comparison uses nested prefixes of the same 2,048 time series, ending at 512 through 65,536 transitions. The [protocol](../../config/evaluation/ar1_comparison_v1.json) fixes the seed, generator, and reference-array hashes. The adaptation panel of Figure 2 and Table 1 use the adaptation study's own cohort. The external forecaster and small-model studies also have their own evaluation sets.

**Which seeds appear in the paper?** The five-architecture curves in Figure 1 use the original two-seed survey. The schedule comparisons in Tables 3 and 6 use the original Berkeley schedule checkpoints for seeds 185, 186, and 188. The Transformer reference in Table 3 uses seeds 185, 186, and 187. The [expanded three-seed survey and independent replications](../final/README.md) are available for comparison.

**Verification detail.** The numerical audit checks file hashes, recomputes survey and packet scores from released forecasts, and regenerates tables from the measurements or training records listed in the [table guide](TABLES.md). The audit writes `verification.json`, `revision_headlines.json`, and the seven CSV files to the output directory. The [figure verifier](FIGURES.md#verification) can also check the drawing inside your copy of the submitted PDF.
