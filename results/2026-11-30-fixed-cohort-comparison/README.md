# Fixed-cohort AR(1) baseline comparison

All curves use the identical 2,048 series, seed 93090003, at nested prefixes 512 through 65,536. Data, oracle, Bayes and history arrays are checked against the existing history-gradient experiment; all 12 new evaluation workers also agree on a SHA256 hash of their complete input streams. Checkpoints and model parameter hashes are verified, and all weights remain unchanged. The original 512-trained GDN predictions already use this cohort and are reused, along with the nine completed continuation models.

This cohort is repeatedly inspected validation data. Its protocol is fixed in `config/evaluation/ar1_comparison_v1.json`. Final confirmation should use an independent unopened cohort.

At history t, the model sees transitions through y_t and predicts y_(t+1). Each longer history extends the same underlying series; it is not a different sample, and it is not a fixed forecast time with an expanding backward window. All models have identical queries at a given history length.

All models use full-history inference. GDN seeds are 185/186/188. The Transformer mean uses 185/186/187; its unavailable seed 188 is omitted from the corresponding panel. Shading spans the seeds of the continuation arms, not a confidence interval. Dashed lines denote from-scratch baselines, not a change in evaluation cohort.

The from-scratch models received 327.68M positions in 2,500 steps; the continuation models received 458.752M positions cumulatively. Matching evaluation data removes a sampling confound; it does not match these training budgets or turn the baseline comparison into a causal training intervention. The three continuation arms remain matched in starting checkpoints, training data, steps and evaluation queries.

New evaluations ran on personal Modal H100 workers with 60-minute caps and no automatic retries. No training was performed. The old cross-cohort plots remain under `results/2026-11-30-history-gradient-baselines` for provenance and are superseded by this comparison.

Reproduce with `scripts/plot_history_gradient_fixed_cohort.py --batch alex_261130_fixed_comparison_154156`. `summary.json` records sources and hashes; `metrics.csv` contains per-seed results.
