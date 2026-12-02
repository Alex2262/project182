# GDN localization and duration experiments

All new runs use seeds 185, 186, 188. Prior GDN comparisons have been recomputed over these same three seeds. The saved Transformer reference uses its existing seeds 185, 186, 187. All final curves use the same 2,048 test series, seed 93040003; the progress curves use the separate 512-series validation cohort. Bands span model seeds, not confidence intervals.

18 fresh runs: all-layer K, final block, all four blocks, all-layer K+alpha, all-layer K+beta, and all-layer K+key-convolution weights. Each starts from its original 512-trained parent and uses the exact previous 250-step, 8k-history, 16-series batch, 4-microbatch accumulation, 32.768M-position adaptation recipe. Fresh Adam, peak LR 3e-5, ten-step warmup, cosine to 3e-6. In block adaptations the input projection, final normalization and scalar head remain frozen. Only named parameters are trainable; frozen hashes are checked. Alpha includes a_proj, A_log and dt_bias; beta includes b_proj. Gate outputs can still change when upstream features change, even if their generating weights are frozen.

Six duration extensions resume the existing final-layer K-only and full-model adaptation endpoints at step 250, restore Adam state, verify and skip the consumed 4,000-series data prefix, and continue through total step 1,000 at fixed LR 3e-6. They add 98.304M positions per run; total adaptation exposure becomes 131.072M. No warmup or data restart. The resumed model predictions match the previous step-250 endpoints.

Parameter counts and optimization difficulty differ across arms. These are finite-budget comparisons, not proofs of unique bottlenecks. The duration comparison changes data/steps intentionally; a flat result is conditional on the low continuation learning rate. Paired bootstrap intervals resample test series within each trained seed and do not include training-seed uncertainty.

## Mean 64k error

| Condition | MSE |
|---|---:|
| Original GDN · train 512 | 0.000436515 |
| Final-layer K · 250 steps | 0.000210914 |
| All-layer K | 0.000191189 |
| Entire final block | 0.000153116 |
| All four blocks | 0.00015042 |
| All-layer K + alpha | 0.000149368 |
| All-layer K + beta | 0.000191374 |
| All-layer K + key convolutions | 0.000187712 |
| Final-layer K · 1,000 steps | 0.000198925 |
| Full model · 1,000 steps | 0.000111666 |
| Full model · 250 steps | 0.000151319 |
| GDN · train 4k | 0.000110819 |
| Transformer · train 512 | 4.02964e-05 |

Reproduce with scripts/summarize_forecast_localization.py --batch alex_261127_gdn_localization_211421. Raw new predictions, manifests, logs and source snapshots are in raw/. Earlier sources are listed in summary.json. Checkpoints remain on personal Modal.
