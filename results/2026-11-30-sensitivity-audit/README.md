# Bayes-aligned finite-response audit

Completed all 24 checkpoints and 331,776 perturbed forecasts. All outputs are finite, weights remained unchanged, and repeated unperturbed predictions match exactly. The two evaluation workers recorded 1,997 seconds in total (33.3 minutes); at the previously recorded configured-worker rate this is approximately $1.60, excluding startup and the failed launcher. Both jobs finished or stopped within their approved caps.

At 16k history and RMS perturbation 0.015, mean aligned gains for the most recent 512 observations are 19.74 (GDN 512), 7.00 (GDN 4k), 7.70 (full-backprop continuation), and 0.96 (Transformer). For observations 8k–16k steps old, the corresponding gains are 0.022, 0.163, 0.170, and 1.001. The broad contrast persists across the three perturbation magnitudes. Orthogonal-control responses vary substantially with magnitude; they should not be used to identify a mechanism from this audit alone.

Frozen AR(1) checkpoints are evaluated on 128 series (IDs 0–127) from the canonical 2,048-series cohort, seed 93090003. The remote workers regenerate the complete cohort and verify its full stream hash and reference-array hashes before subsetting. The uploaded FP32 observations must match the regenerated observations exactly. This is repeatedly inspected validation data.

There are eight checkpoint conditions and three training seeds each: GDN trained on 512, 1k, 2k, or 4k histories; reset, detached-carry, and full-backprop continuation; and the 512-trained Transformer. GDN seeds are 185, 186, and 188; Transformer seeds are 185, 186, and 187. Continuation checkpoints have more training positions than the from-scratch models.

## Perturbations and measurements

At histories 2k, 8k, and 16k, we perturb observations in disjoint age bands: 1–512, 513–2,048, 2,049–8,192, and 8,193–16,383 steps before the query, where available. The current observation and initial observation remain fixed. Adjacent transition tokens are rebuilt from the modified observations.

Within each band, one direction follows the exact Bayes forecast's input gradient, normalized to unit RMS. A second direction is a random sign vector projected orthogonally to that gradient and normalized to the same RMS. Both signs are evaluated at RMS magnitudes 0.005, 0.015, and 0.05 (1%, 3%, and 10% of innovation standard deviation). Directions are prepared once and shared across models. Exact finite Bayes forecasts are recomputed on the modified FP32 observations.

For a model and a series, the centered response is `(prediction_plus - prediction_minus) / 2`. Let `r` be the model's response vector over series and `b` the corresponding Bayes-aligned response. The plotted aligned gain is `dot(r, b) / dot(b, b)`. A gain of one matches the Bayes response along this tested direction; a smaller gain means a weaker response, and a larger gain means a stronger response. This is not forecasting MSE; lower is not always better. Gain alone does not measure all response errors, which are also saved in `summary.json`.

The orthogonal-control plot shows the RMS model response divided by the RMS Bayes response in the aligned direction at the same history, band, and magnitude. Orthogonality is local; it does not guarantee zero finite Bayes response. The exact finite Bayes control is plotted too.

## Figures

- `aligned_response.png` / `.pdf`: principal 16k result, magnitude 0.015.
- `gain_by_history.png` / `.pdf`: all eight conditions at 2k, 8k, and 16k.
- `sensitivity_by_seed.png` / `.pdf`: individual seeds; the unmatched Transformer seed 187 is explicitly labeled beside GDN seed 188.
- `perturbation_sizes.png`: checks sensitivity to perturbation magnitude.
- `sensitivity_16k.png` / `.pdf`: aligned responses and orthogonal controls.
- `discounted_response_comparison.png` / `.pdf`: GDN responses beside discounted least-squares estimators with fixed 512- and 2,048-step half-lives from the earlier predictor grid. These reference estimators are computed on CPU with no additional model fitting.

Lines average seeds and shading spans seed extrema, not confidence intervals. The aligned-response plots use a symmetric logarithmic axis near zero to retain small negative gains. A gain of one is the reference target.

## Interpretation limits

These are finite input interventions on the whole forecasting function, not measurements of stored information or direct identification of forgetting gates. The experiments can establish age-dependent responsiveness without separating storage, retrieval, and readout. BF16 forward arithmetic can affect responses to small perturbations; the magnitude sweep and exact repeats should be considered before interpreting orthogonal responses or very small gains. No new parameters are fitted in this audit.

## Execution and reproduction

One personal A100 80GB worker runs checkpoints sequentially, with GDN batch 32/chunk 4,096 and Transformer batch 16/chunk 2,048. Inputs, weights, and regression readouts are FP32, backbone operations use the existing BF16 policy, and TF32 is disabled. Every base/perturbed evaluation uses the same nested query/chunk boundaries and fresh caches. Weights are hashed before and after evaluation; an unperturbed 16k forward pass is repeated for each checkpoint.

The first submitted launcher failed before evaluation. Its corrected job saved completed checkpoints at its approved time limit; the explicitly approved follow-up evaluates only unfinished checkpoints and restores the verified compilation cache. Exact configurations, checkpoint hashes, status, and timings are in `raw/manifest_alex_*.json`. Initial worker sources are archived in `source_initial/`.

Raw predictions are in `raw/<condition>_s<seed>.npz`. Prepared inputs and exact Bayes responses are in `../2026-11-30-cpu-predictor-audit/perturbations/`. The CPU scripts `scripts/analyze_classical_sensitivity.py` and `scripts/analyze_sensitivity_audit.py` regenerate the analysis and plots without GPU access.
