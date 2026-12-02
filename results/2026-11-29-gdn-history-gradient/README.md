# Forward-history versus gradient-history ablation

Nine runs compare full long-context backpropagation, carried state with gradients detached every 512 positions, and state reset every 512 positions. Seeds are 185, 186 and 188. Each seed's three arms start from the same fixed-512-trained, 4-layer x width-256 GDN parent.

## Completion status

All nine runs finished their prescribed 1,000 steps. Means and observed ranges use all three matched seeds.

## Matched protocol

All arms use identical 16k AR(1) streams, all-position noisy-target loss, 1,000 fresh-Adam updates, and 131.072M added positions. State includes recurrent matrices and convolution caches. Each update uses eight streams, microbatch two, and four accumulation passes; weights update only after the complete batch. All parameters are trainable. Clip norm is 1 after accumulation. LR warms from 3e-6 to 3e-5 over 40 steps, then decays by cosine to 3e-6. Workers use personal Modal A100 80GB GPUs with 90-minute caps and no automatic retries.

The validated implementation batches feed-forward computation by layer while preserving the specified recurrent and convolution gradient boundaries. The separate benchmark checked forward outputs, parameter gradients, and prefix-gradient blocking against the original segmented implementation. Its source hashes are recorded in the run configurations. Evaluation always restores ordinary full-history inference.

## Evaluation and figures

The final 1,000-step checkpoint is primary. All models use the same 2,048 fresh test series (seed 93090003); development uses 256 series (seed 93090001). Training streams use seed 94030003 across arms and model seeds. Parent checkpoints received 327.68M positions; adapted checkpoints received 458.752M cumulatively.

- `history_by_seed`: all three conditions, original parent, and Bayes reference at each test history, separately for each seed.
- `history_mean`: means and observed ranges across complete matched seeds only. Bands are not confidence intervals.
- `learning_curves`: full-history 64k validation error versus adaptation steps.

Paired bootstrap intervals in `summary.json` resample test series within each model seed; they do not measure uncertainty across training seeds. Raw predictions, references, logs, source snapshots and configs are retained. Checkpoints remain on personal Modal.

The parent curve averages the risks from repeated evaluations of each unchanged checkpoint across its three workers; it does not average their predictions into an ensemble. These repeats are not additional training seeds. Small worker-to-worker numerical differences were observed at initial validation despite identical checkpoint hashes. `parent_repeat_audit` records the final repeated-evaluation spread rather than assuming bitwise-identical predictions.

## Interpretation

Full versus detached carry measures the contribution of gradients crossing 512-step boundaries under this recipe. Detached carry versus reset measures carried-state exposure under truncated gradients. Reset clears convolution state as well as recurrent state. Equal steps and positions do not imply equal computational cost or equally optimal optimization. These are continuation experiments, not training from random initialization.

## Completed three-seed results

Seed 188's detached-carry retry finished on personal Modal in 37.1 minutes, including final evaluation. It repeated the approved 1,000-step recipe from the original 512-trained parent. The original interrupted attempt is retained as provenance and excluded from final comparisons. `retry_resolution.json` identifies the successful replacement; `partial_before_seed188_retry` preserves the earlier incomplete summary.

All nine completed runs have the same training-data hash, 131.072M additional positions, and identical test references. At 64k, mean conditional-mean MSE over seeds 185, 186 and 188 is 4.18e-4 for the original parent, 3.70e-4 for reset continuation, 1.41e-4 for detached carry, and 7.95e-5 for full backpropagation. The ordering full < detached carry < reset holds separately in all three seeds. Detached carry reduces the mean risk by 61.8% relative to reset; full backpropagation reduces it a further 43.7%.

Full-backpropagation error averages 7.71e-5 at 8k, 7.95e-5 at 16k, and 7.95e-5 at 64k. Thus the remaining plateau begins within the 16k adaptation training length and persists under extrapolation.

`plateau_by_coefficient.png` and its JSON split the existing full-backpropagation predictions into four absolute-coefficient ranges. The plateau appears throughout these ranges. The highest range, |a| >= 0.8, accounts for 15.7% of the series and roughly 28–33% of 64k error across seeds; it does not explain most of the aggregate error. This is a descriptive analysis of already inspected predictions, not a new confirmation cohort. Reproduce it with `scripts/plot_history_gradient_coefficient_bins.py`; no GPU is needed.
