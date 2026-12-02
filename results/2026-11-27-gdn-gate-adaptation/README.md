# GDN gate adaptation

24 fresh adaptations, eight conditions across seeds 185, 186, 188. All start from original fixed-512 parents, use the same 250-step 8k-history recipe, batch 16, 32.768M positions, and fresh Adam with peak LR 3e-5. Ten warmup steps; cosine to 3e-6. The same training data stream is verified by hash across old and new controls. Only named parameters are trained; frozen hashes are unchanged. Alpha includes a_proj, A_log and dt_bias; beta includes b_proj. Constants-only means A_log/dt_bias; projection-only means a_proj. These gates remain input-dependent.

Final plots use the same 2,048 series, seed 93040003, repeatedly inspected during development. Validation curves use a separate 512-series cohort. GDN comparisons use seeds 185,186,188; Transformer uses existing seeds 185,186,187. Bands span training seeds. Paired bootstrap intervals resample series within a seed and do not capture training-seed uncertainty. All adaptation controls shown use 250 steps. Trained-4k and Transformer are separately trained baselines, not equal-total-data adaptations.

Gate profiles record the first eight evaluation series before/after, using the same streamed path. Hooks were verified to leave predictions bitwise unchanged. Means cover positions 1–64k; full interval means and quantiles are in manifests. Head identity is only aligned within a seed. Frozen gate weights can still produce changed outputs when upstream layers change. These finite-budget adaptations locate sufficient repairs, not unique causes.

| Condition | Trainable parameters | Mean 64k MSE |
|---|---:|---:|
| Original GDN · train 512 | — | 0.000436515 |
| Final-layer K | 65536 | 0.000210914 |
| Full-model adaptation | 4484897 | 0.000151319 |
| All-layer K | 262144 | 0.000191189 |
| All-layer K + α | 266272 | 0.000149368 |
| GDN · trained on 4k | — | 0.000110819 |
| Transformer · trained on 512 | — | 4.02964e-05 |
| All-layer α | 4128 | 0.000314332 |
| All-layer β | 4096 | 0.000334319 |
| All-layer α + β | 8224 | 0.000269798 |
| Final-layer K + α | 66568 | 0.000170479 |
| Final-layer α | 1032 | 0.000377642 |
| All-layer K + α + β | 270368 | 0.000148226 |
| α offsets/scales only | 32 | 0.00043058 |
| α input projections only | 4096 | 0.000314732 |

## Findings at 64k

Gate-only adaptation reduces mean error by 28.0% (alpha), 23.4% (beta), and 38.2% (both), relative to the original parent. All-layer K+alpha remains substantially better. Final-layer K+alpha improves over final-layer K in each seed, but all-layer K+alpha is better in each seed and reduces the mean error a further 12.4%. Adding beta to all-layer K+alpha changes the mean by only 0.8%; the per-seed paired interval favors it in one seed and includes zero in the other two. Alpha input-projection adaptation closely tracks complete alpha adaptation (mean errors differ by 0.13%); offsets/scales alone improve only 1.36% under this schedule. This does not rule out a stronger offsets/scales intervention under a different optimization budget.

The gate measurements show both increases and decreases in mean decay across heads; a uniform reduction of forgetting is not a description of these adaptations. This is a small descriptive subset, not an attribution experiment.

Reproduce with scripts/summarize_forecast_gate_adapt.py --batch alex_261127_gdn_gate_adapt_213829. Source paths, checks, configs, predictions and logs are included; weights remain on personal Modal.
