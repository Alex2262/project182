# History-gradient ablation versus historical baselines

**Superseded by the [matched 2,048-series comparison](../2026-11-30-fixed-cohort-comparison/README.md).** This earlier mixed-cohort overlay is retained for provenance.

All curves use full-history inference on the same AR(1) distribution and reference 4-layer, width-256 models. Predictions were rescored against their own oracle conditional-mean arrays. No GPU jobs or new model evaluations were performed.

The current full/detach/reset models and original 512-trained GDN parents use cohort 93090003 (2,048 series). The from-scratch 1k/2k GDNs use cohort 920000000 (512 series). The from-scratch 4k GDNs and 512-trained Transformer use cohort 93040003 (2,048 series). Dashed lines identify historical baselines evaluated on different series. Dotted lines show the Bayes reference separately for all three cohorts. These comparisons are descriptive; no paired significance claims or precise cross-cohort improvement percentages are made.

All GDN curves use seeds 185, 186 and 188. The Transformer mean uses seeds 185, 186 and 187. The seed-188 panel omits the Transformer because that checkpoint is unavailable. Shading in the aggregate plot spans the three seeds of each adaptation arm; it is not a confidence interval. Parent risks are averaged across repeated evaluations, without averaging predictions into an ensemble.

From-scratch models received 327.68M positions in 2,500 updates. The three continuation arms received 131.072M additional positions in 1,000 updates (458.752M cumulative). Thus historical baselines also differ in total training budget. The carry/detach/reset arms remain matched to each other in data, starting weights, updates, and evaluation queries.

Reproduce with `scripts/plot_history_gradient_baselines.py`. `summary.json` lists exact source directories and cohorts; `metrics.csv` contains per-seed curves.
