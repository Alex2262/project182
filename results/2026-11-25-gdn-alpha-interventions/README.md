# Frozen GDN alpha interventions

Eight checkpoints: training contexts 512, 1024, 2048, 4096, seeds 185 and 186. Each checkpoint is evaluated unchanged and with alpha raised to 0.5 or 2 in each of its four layers separately. All heads of the selected layer are affected at every position. No optimizer steps are taken.

The implementation temporarily adds log(c) to the selected layer's A_log, then restores it exactly. Other parameters, including beta projections, are unchanged. Downstream beta activations can respond to changed hidden states. Checks verify the intended log-alpha multiplier, exact selected-layer beta inputs, unchanged other parameters, exact restoration, and reproduction of prior 64k control predictions.

Evaluation uses the same 512 AR(1) validation series, seed 920000000, at histories 512, 2048, 8192, 16384, 65536. Every history is a fresh forward pass. The metric is MSE against a*y_t. Noisy-target MSE additionally includes innovation variance 0.25.

- alpha_64k and alpha_512 show intervention MSE divided by each unchanged checkpoint's MSE. Blue is better, red is worse; annotations are unclipped ratios.
- selected_history chooses the best mean 64k setting across the two seeds for each training context (including control) and shows the same choice for both seeds. This is exploratory validation selection, not independently confirmed improvement.
- all_history shows every setting, with means and min/max seed ranges.
- metrics.csv contains per-seed errors and paired per-series standard errors of error differences. These standard errors do not measure training-seed uncertainty.
- raw contains predictions, references, resolved configurations, source snapshots, and validation checks.

No beta interventions, retraining, commits, or pushes were performed for this sweep.
