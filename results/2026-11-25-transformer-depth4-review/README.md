# All depth-4, width-256 Transformer baselines

Recomputed from every completed baseline run found in the released results and local experiment artifacts on 2026-11-25. Eight NoPE Transformer runs, three configurations, and 24 saved long-history checkpoint evaluations. All models have four layers and width 256; all train on alternating 64/2,048-transition histories with 8,192 prediction positions per optimizer step, linear warmup, and cosine decay.

![Final checkpoint comparison](transformer_endpoints.png)

| Schedule | Seeds | 2k full-history MSE | 64k full-history MSE | 64k latest-2k MSE |
|---|---|---:|---:|---:|
| 40k steps, peak LR 1e-4 | 185, 186, 187 | 1.71408e-4 | 5.59259e-5 | 2.00296e-4 |
| 40k steps, peak LR 3e-4 | 185, 186, 187 | 1.67798e-4 | 5.28243e-5 | 1.97631e-4 |
| Fresh 80k steps, peak LR 1e-4 | 185, 186 | 1.61319e-4 | 5.28403e-5 | 2.01259e-4 |

The error is MSE against the oracle mean a*y[t], not noisy-target error. The same 512 validation series are used throughout. Shading spans training seeds and is not a confidence interval. 2k means 2,048 transitions. Both axes in the history plots are logarithmic.

At 64k the full-history Bayesian reference is 3.59153e-6, approximately 15 times below the final Transformer errors. Full history improves accuracy substantially relative to latest-2k replay, but the final curves flatten around 32k–64k. This supports robust history use relative to the GDN degradation, not Bayes-optimal scaling.

Restricting the 40k LR-1e-4 group to the same seeds 185/186 as the 80k group gives 64k errors of 6.34277e-5 versus 5.28403e-5, a 16.7% reduction. These are separate fresh runs with different cosine-schedule horizons, so the comparison does not isolate additional training steps. The three-seed 40k LR-3e-4 mean is close to the two-seed 80k mean; that is not an equivalence claim.

## Additional views

- `transformer_individual_seeds.png` / `.pdf`: every final trained instance, with full and latest-2k policies.
- `transformer_all_checkpoints.png` / `.pdf`: every saved history curve, grouped by full training schedule.
- `transformer_learning.png` / `.pdf`: 2k validation error against training step. The horizontal axis is linear, vertical axis logarithmic.
- `metrics.csv`: all per-run/checkpoint/history/policy values, recomputed from predictions.
- `summary.json`: endpoint aggregates, run identities, parameter counts, and hashes of source prediction files.
- `make_plots.py`: reproduces all figures with NumPy and Matplotlib from the two earlier result bundles.

All prediction arrays were checked for finiteness, shared references, equality of full/suffix at 2k, and agreement with saved metrics and overlapping quick-validation records. No training or GPU evaluation was launched for this review. No claim of convergence or independent-test confirmation is made.

## Existing GDN layer intervention

The completed `../2026-11-24-long-context-adaptation/layer_ablation.csv` evaluates original 40k GDN seeds 185/186 on the first 64 validation series at 16k and 64k. The model processes the prefix up to query minus 2,048 transitions; selected cached states are then zeroed, and the final 2,048 transitions are processed. Model weights are unchanged.

At 64k, zeroing layer 3 recurrent memory reduces MSE by 74.8% and 49.9%; zeroing all recurrent memories reduces it by 94.1% and 54.1%. Convolution-only reset has little effect; layer 4 effects differ across seeds. This identifies an effective intervention site. It does not establish that layer 3 originates the failure, that state norms explode, or that the gate values themselves are responsible.
