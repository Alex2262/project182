# Forward-history versus gradient-history ablation

Nine runs compare full long-context backpropagation, carried state with gradients detached every 512 positions, and state reset every 512 positions. Seeds are 185, 186 and 188. Each seed's three arms start from the same fixed-512-trained, 4-layer x width-256 GDN parent.

## Completion status

Eight runs finished. Detached-carry seed 188 was terminated after 972 recorded steps during a Modal connection failure. Its latest durable model/optimizer checkpoint is step 500; no final test result exists. The original manifest still says `training`, but the remote call reports `TERMINATED`. No retry has been submitted. The mean comparison uses only the two complete matched seeds, 185 and 186; the per-seed figure also shows the completed seed-188 arms. All completed runs reached their prescribed 1,000 steps.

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

## Current findings

The two complete matched seeds (185 and 186) give the following mean conditional-mean MSE at 64k, on 2,048 shared fresh series.

| Training condition | MSE |
|---|---:|
| Original 512-trained parent | 3.96e-4 |
| Reset every 512 during continuation | 3.21e-4 |
| Carry state; detach gradients every 512 | 1.28e-4 |
| Full 16k backpropagation | 7.29e-5 |

The ordering full < detached carry < reset holds separately in both complete seeds. Carrying state reduces mean error by approximately 60% relative to reset training; full backpropagation reduces it by a further 43% relative to detached carry. Full versus reset also agrees in seed 188, whose detached-carry final result is missing. This supports contributions from both forward-history exposure and cross-boundary gradients under this continuation recipe. It does not identify a particular gate or stored statistic as the cause. Full backpropagation still largely plateaus beyond 8k and remains well above the Bayesian reference.
