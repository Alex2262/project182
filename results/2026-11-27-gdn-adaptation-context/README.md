# Iso-token GDN adaptation context sweep

18 fresh runs: full-model and all-layer K+a_proj adaptation, each at 4k/8k/16k contexts, seeds 185/186/188. Original fixed-512 4x256 parents; fresh Adam. Exactly 1,000 steps, 131,072 positions per step and 131.072M new positions in every run. Batches 32/16/8; microbatches 8/4/2; four accumulation steps. Peak LR 3e-5; 40-step linear warmup from 3e-6 and cosine to 3e-6. All-position noisy next-observation MSE. Validation checkpoints 25/50/100/250/500/1000.

Only k_proj and a_proj in all four layers are trainable in restricted runs; A_log, dt_bias, beta, all other backbone parameters, input projection and scalar readout are frozen. Full runs train everything. Parameter selectors, frozen hashes, initial predictions and data hashes are verified. Training streams are identical between full and restricted runs within each context; different contexts use different numbers of independent series, so the observation arrays are not identical across contexts. The common sampler preserves prefixes for a given series. Batch-8 support was checked against concatenated batch-16 draws across a sampler block boundary.

Evaluation uses the same repeatedly inspected 2,048 series (seed 93040003) at 512 through 64k. Learning curves use separate 512-series validation data (seed 93040001). GDN comparisons use seeds 185/186/188; Transformer retains existing seeds 185/186/187. Bands span training seeds; paired bootstrap intervals resample series within each seed and do not represent training-seed uncertainty. The 4k-trained GDN and Transformer are separately trained references with 327.68M base positions; adapted GDNs receive another 131.072M positions.

Historical 8k controls are shown separately because their schedules and/or added data budgets differ. The old 1,000-step full-model continuation used a 250-step schedule followed by 750 steps at LR 3e-6. New runs have a fresh 1,000-step schedule; even their step-250 checkpoint is not the same intervention as an old 250-step run. These are finite-budget comparisons, not statements about the best possible optimization of each subset.

| Condition | Mean 64k MSE |
|---|---:|
| Original GDN · trained 512 | 0.000436515 |
| GDN · trained 4k | 0.000110819 |
| Transformer · trained 512 | 4.02964e-05 |
| Full · previous 250-step schedule | 0.000151319 |
| K+a_proj · previous 250-step schedule | 0.000149662 |
| Full · previous 250 + 750 continuation | 0.000111666 |
| Full · adapt 4k | 0.000120548 |
| Full · adapt 8k | 8.16187e-05 |
| Full · adapt 16k | 7.72901e-05 |
| K+a_proj · adapt 4k | 0.000113368 |
| K+a_proj · adapt 8k | 9.1715e-05 |
| K+a_proj · adapt 16k | 7.63498e-05 |

Reproduce with scripts/summarize_forecast_adapt_context.py --batch alex_261127_gdn_adapt_context_223234. Raw predictions, logs, manifests, source snapshots and resolved configs are included; model checkpoints remain on personal Modal.

## Findings

All 18 runs finished on personal Modal; the app stopped with zero active tasks after 21 minutes 8 seconds. Recorded in-worker time totals 2.911 hours, including evaluation.

- At 64k, full-model adaptation errors for 4k/8k/16k training histories are 1.2055e-4, 8.1619e-5, and 7.7290e-5. The corresponding K+a_proj errors are 1.1337e-4, 9.1715e-5, and 7.6350e-5.
- Both methods improve from 4k to 8k adaptation at 64k in all three seeds, with paired series-bootstrap intervals favoring 8k in each seed. Increasing to 16k further helps K+a_proj in all three seeds; the smaller full-model improvement has intervals including zero in two seeds.
- At 16k adaptation, K+a_proj uses 266,240 trainable parameters (5.94% of the model) and obtains a 64k mean error close to full tuning of 4,484,897 parameters. Two within-seed difference intervals include zero; seed 188 favors K+a_proj. This is not a formal equivalence claim.
- All 8k and 16k adaptations beat the separately 4k-trained GDN at the 64k query in every seed; these baseline comparisons have different total training-data budgets. The best restricted mean is 31.1% below the 4k GDN reference but still 1.89 times the Transformer mean.
- The adapted GDN curves remain approximately flat from 8k through 64k, whereas the Transformer continues improving. Longer adaptation histories lower the long-history error level; they have not restored the full benefit available from additional evidence. Short-query accuracy changes slightly in the opposite direction as adaptation context increases.
- Restricted tuning has smoother early validation improvement; full tuning has substantial early error spikes, especially at 16k. Final finite-budget outcomes depend on optimization as well as the trainable subset.

The experiment supports K+a_proj as a sufficient small parameter subset for these adaptation gains. It does not establish that these parameters uniquely caused the original limitation, nor that the remaining plateau is an architectural capacity limit. Across contexts, keeping positions and steps fixed changes the number of independent sequences per batch.
