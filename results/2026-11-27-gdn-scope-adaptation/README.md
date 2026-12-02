# GDN parameter-scope adaptation

12 fresh adaptations, four conditions across seeds 185, 186, 188. Original fixed-512 parents; 250 steps at history 8k, batch 16, 32.768M positions, fresh Adam, peak LR 3e-5, ten-step warmup and cosine to 3e-6. Training data hashes match every included 250-step adaptation control. All frozen parameter hashes and parent predictions are verified.

The four conditions are (1) all-layer k_proj+a_proj, with A_log/dt_bias frozen; (2) normalization only: attn_norm, mlp_norm, attention o_norm, and final backbone.norm; (3) all-layer q_proj, g_proj, o_norm, o_proj, and all MLP projections, with attention/MLP pre-norms and final norm frozen; (4) all-layer q_conv1d/k_conv1d/v_conv1d weights. Input and scalar output projections are frozen throughout. Exact selected names are in every config and checked in workers. All-layer Q/output/MLP preserves the first recurrent matrix on diagnostic series; later recurrent states can change through upstream features.

Final plots use the same 2,048 evaluation series (seed 93040003), repeatedly inspected during development. Separate 512-series validation curves. GDN comparisons use seeds 185,186,188; Transformer uses existing seeds 185,186,187. Bands span model seeds, not confidence intervals. Paired bootstrap intervals resample evaluation series within each model seed. The trained-4k GDN and Transformer are separately trained references; adapted models receive extra training positions. All adaptation controls shown use 250 steps.

Gate profiles use the first eight evaluation series before/after, with a prediction-preservation check. Frozen gate weights can produce changed gates when their inputs change. These finite-budget comparisons locate sufficient adaptation subsets; they do not establish unique causes or optimal achievable performance for each subset.

| Condition | Trainable parameters | Mean 64k MSE |
|---|---:|---:|
| Original GDN · train 512 | — | 0.000436515 |
| Final-layer K | 65536 | 0.000210914 |
| Full-model adaptation | 4484897 | 0.000151319 |
| All-layer K | 262144 | 0.000191189 |
| All-layer K + α | 266272 | 0.000149368 |
| GDN · trained on 4k | — | 0.000110819 |
| Transformer · trained on 512 | — | 4.02964e-05 |
| Final-layer Q/output/MLP | 917632 | 0.000263325 |
| All-layer a_proj only | 4096 | 0.000314732 |
| All-layer α | 4128 | 0.000314332 |
| All-layer K + a_proj | 266240 | 0.000149662 |
| Normalization only | 2816 | 0.000325229 |
| All-layer Q/output/MLP | 3670528 | 0.000161932 |
| Short convolutions only | 16384 | 0.00022767 |

## Findings at 64k

All four subsets improve on their original parents in each seed. Mean error reductions are 65.7% for K+a_proj, 62.9% for all-layer Q/output/MLP, 47.8% for convolutions, and 25.5% for norms. K+a_proj differs from complete K+alpha adaptation by only 0.2% in mean error; within each seed the paired series-bootstrap interval for their difference includes zero. This is close observed performance, not a formal equivalence claim.

Extending Q/output/MLP adaptation from the final layer to all four reduces mean error by 38.5%, with improvement in every seed. It remains 7.0% above full-model adaptation at 64k, and is worse in every seed. K+a_proj trains about 6% of model parameters; the Q/output/MLP subset trains about 82%. The broader alternative recovers much of the gain without changing K/V or alpha/beta parameter tensors, so the effective K+a_proj repair does not identify a unique original bottleneck. Upstream feature changes can still alter later states and gate values.

Reproduce with scripts/summarize_forecast_scope_adapt.py --batch alex_261127_gdn_scope_adapt_220220. Source paths, checks, configs, predictions and logs are included; weights remain on personal Modal.
