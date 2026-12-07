# Local beta-decay pilot (2026-12-02 / 03)

Script: `scripts/local_beta_decay_pilot.py`. Run on an M4 Pro laptop (MPS), torch 2.10
(torch 2.3's MPS `solve_triangular` is wrong and makes the GDN memory blow up; do not use it).

```
uv run --no-project --python 3.12 --with torch==2.10.0 --with numpy==2.2.6 --with scipy==1.16.3 \
  python -u scripts/local_beta_decay_pilot.py --out results/2026-12-02-local-beta-decay-pilot --arms ...
```

Logs: `batch1_base_learned_split.log` (base/learned/split),
`batch2_slow_combined_learned05.log` (slow/combined/learned05).
Plain-language summary of the whole study: [`SUMMARY.md`](SUMMARY.md).
All 18 runs are in `results.json` (MSE vs the oracle mean `theta*y`, per-series SE, gates).
`results_batch1_backup.json` has only the first 9 runs.

## Question

The LMS view: the delta rule is online regression with step size beta. A constant step
size leaves a misadjustment floor; the Bayes forecaster behaves like a 1/t step size.
Training on short histories never rewards a shrinking step, and the gates do not see
position. If we build in `beta_t *= min(1, T0/t)^p`, does a GDN trained only on 128-step
histories keep improving past 128?

## Setup

- Small GDN: 4 layers, width 128, 4 heads, key dim 32 (pure-PyTorch `src/forecast_models.py`).
- Training: 128-step AR(1) histories, batch 64, 2,500 steps, Adam 1e-3, warmup + cosine.
  Same training data and the same initial weights for every arm within a seed.
- Eval: dev cohort (seed 777001, 512 series, length 4096). This is **not** the canonical
  `ar1_comparison_v1` cohort.
- 3 seeds per arm. T0 = 16 everywhere.

| Arm | What changes |
|---|---|
| base | nothing |
| learned | p learnable per head, starts at softplus(-4) ~ 0.02 |
| split | half the heads fixed p = 1 (beta ~ 1/t); default alpha |
| slow | half the heads start at alpha ~ 0.999; no decay |
| combined | slow alpha start + p = 1 on the same heads (the 2x2 with base/split/slow) |
| learned05 | p learnable per head, starts at 0.5 on all heads |

## Results (mean of 3 seeds, MSE)

| Arm | 128 | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|
| Bayes | 1.44e-3 | 8.13e-4 | 4.66e-4 | 1.90e-4 | 1.05e-4 | 6.61e-5 |
| base | 1.64e-3 | 1.29e-3 | 1.53e-3 | 1.80e-3 | 2.02e-3 | 2.35e-3 |
| learned | 1.64e-3 | 1.28e-3 | 1.48e-3 | 1.69e-3 | 1.85e-3 | 2.09e-3 |
| split | 1.64e-3 | 1.45e-3 | 2.64e-3 | 5.35e-3 | 9.08e-3 | 1.52e-2 |
| slow | 1.65e-3 | 1.24e-3 | 1.48e-3 | 1.95e-3 | 2.63e-3 | 3.34e-3 |
| combined | 1.64e-3 | 1.31e-3 | 1.89e-3 | 3.26e-3 | 5.38e-3 | 9.99e-3 |
| **learned05** | 1.60e-3 | **1.18e-3** | **1.13e-3** | **1.05e-3** | **1.22e-3** | 1.85e-3 |

Ratio to base for the same seed (s0 / s1 / s2):

| Arm | 1024 | 2048 | 4096 |
|---|---|---|---|
| learned | 0.90 / 0.88 / 1.02 | 0.89 / 0.83 / 1.02 | 0.84 / 0.81 / 1.00 |
| learned05 | 0.43 / 0.75 / 0.62 | 0.40 / 0.73 / 0.71 | 0.44 / 1.21 / 0.82 |
| slow | 0.98 / 0.91 / 1.33 | 0.94 / 0.98 / 1.96 | 0.83 / 1.30 / 2.17 |
| combined | 1.39 / 1.86 / 2.21 | 1.86 / 2.65 / 3.52 | 2.95 / 4.95 / 5.11 |
| split | 3.63 / 3.61 / 1.81 | 5.76 / 4.88 / 2.86 | 7.65 / 7.70 / 4.20 |

Final training loss is the same across arms (~0.258). The changes only show up at
histories longer than the training length.

## Takeaways

1. **The p initialization decides the outcome; training does not.** In both learned
   arms, p ends up near where it started: about 0.02 for `learned` and 0.42 to 0.59 for
   `learned05`, in every head and every seed. At 128 steps the training loss gives almost
   no gradient signal on p. The training loss is the same, but starting at 0.5 instead of
   0.02 cuts the error at 1024 by 25 to 57%.
2. **beta ~ 1/sqrt(t) on every head works up to about 2k steps.** `learned05` is the only
   arm whose error keeps falling past the 128-step training length (1.60e-3 at 128 to
   1.05e-3 at 1024), and it beats base at 512 to 2048 on every seed. It does not fix
   the long run: error turns back up after about 1 to 2k steps, one seed is worse than
   base at 4096, and the error is still about 28 times Bayes.
3. **beta ~ 1/t is too fast when the head still fades.** With alpha < 1 the memory halves
   every ln2/(1 - alpha) steps (about 700 at alpha = 0.999). 1/t writes cannot keep up, so
   the memory drains (`split` and `combined` both get much worse). A 1/t step only matches
   Bayes/RLS when alpha is exactly 1.
4. **A slow-alpha start alone is not reliable.** At 4096 it ranges from 0.83 to 2.17 times
   base. A head that barely fades but keeps writing at full strength stays noisy. This
   bears on the slow-decay-head initialization proposal: it needs the write strength to
   shrink as well.

Refined hypothesis: shrinking beta helps when its rate matches the head's fading rate.
1/t needs alpha = 1. With alpha < 1, a slower decay such as 1/sqrt(t) works for a while.

## Follow-up: [`../2026-12-03-p-init-and-training/`](../2026-12-03-p-init-and-training/README.md) (complete)

Runner: `scripts/run_p_init_and_training.sh`. Each run saves `p_trajectory` (p every 100 steps).
Note: the laptop's Low Power Mode on battery slows MPS roughly 30x; run it plugged in.

### 128-step training, all 3 seeds (with the arms above), mean MSE

| Arm | p start -> end | 128 | 512 | 1024 | 2048 | 4096 | 4096 / base (s0/s1/s2) |
|---|---|---|---|---|---|---|---|
| base | - | 1.64e-3 | 1.53e-3 | 1.80e-3 | 2.02e-3 | 2.35e-3 | 1 |
| learned (softplus) | 0.02 -> 0.02 | 1.64e-3 | 1.48e-3 | 1.69e-3 | 1.85e-3 | 2.09e-3 | 0.84 / 0.81 / 1.00 |
| **learned2** | 0.1 -> 0.14-0.17 (0.09-0.34) | 1.61e-3 | 1.17e-3 | 1.00e-3 | 9.65e-4 | 9.75e-4 | **0.26 / 0.48 / 0.53** |
| learned05 | 0.5 -> 0.5 (0.42-0.59) | 1.60e-3 | 1.13e-3 | 1.05e-3 | 1.22e-3 | 1.85e-3 | 0.44 / 1.21 / 0.82 |
| learned1 | 1.0 -> 0.96 (0.85-1.05) | 1.63e-3 | 3.97e-3 | 1.04e-2 | 2.16e-2 | 4.32e-2 | 17 / 25 / 15 |
| **rls** (half the heads alpha = 1, p = 1) | fixed | 1.66e-3 | 1.04e-3 | 8.43e-4 | 7.32e-4 | 8.50e-4 | **0.32 / 0.39 / 0.39** |

Training loss is the same across arms (~0.258).

Takeaways (these revise point 1 above):
- **Long-history error depends sharply on the starting p, and training barely fixes it.**
  The optimum is small but not zero (about 0.1 with alpha < 1); 0.5 is unstable across
  seeds and 1.0 is catastrophic. The training loss on 128 steps cannot tell these apart.
- **Training does push p, but slowly and toward the middle.** p rises from 0.1 (mostly in
  the first 1k steps) and falls from 1.0, by about 0.05-0.2 over 2,500 steps. It does not
  close the gap. The `learned` arm barely moved partly because of its parameterization:
  Adam normalizes the step on p_raw, so each step moves p only sigmoid(-4) ~ 0.018 times
  as much. The comment in the script about it training ~50x slower is correct.
- **1/t writes work when alpha = 1.** `rls` and `split` use the same 1/t schedule. With
  alpha fixed at 1 on those heads, `rls` beats base on every seed and keeps improving to
  about 2k steps. With the default fading alpha, `split` is 4-8x worse than base. `rls`
  is the most consistent arm. It is still about 13x Bayes at 4096.

### 512-step training (batch 16, same tokens per step), all 3 seeds, mean MSE

| Arm | p end (s0/s1/s2) | 512 | 1024 | 2048 | 4096 | 4096 / base (s0/s1/s2) |
|---|---|---|---|---|---|---|
| base | - | 7.17e-4 | 4.99e-4 | 5.62e-4 | 7.45e-4 | 1 |
| learned2 (p0 = 0.1) | 0.13 / 0.14 / 0.13 | 6.87e-4 | 4.33e-4 | 4.00e-4 | 3.93e-4 | 0.48 / 0.55 / 0.59 |
| learned05 (p0 = 0.5) | 0.50 / 0.51 / 0.51 | 6.66e-4 | 4.06e-4 | 3.69e-4 | 3.80e-4 | 0.36 / 0.72 / 0.54 |
| learned1 (p0 = 1.0) | 0.97 / 0.97 / 0.97 | 6.70e-4 | 6.02e-4 | 2.15e-3 | 9.48e-3 | 8.8 / 15 / 17 |

Training loss is the same across arms (0.2529-0.2530).

- **Longer training histories do not let training find p.** At 512 steps p moves no more
  than at 128 (0.1 -> 0.13, 0.5 -> 0.50, 1.0 -> 0.97). The starting value still decides
  the outcome.
- **What longer training changes is when a bad p breaks down.** p0 = 1.0 breaks down
  after about 2x the training length either way: at 256 with 128-step training, and at
  about 1-2k with 512-step training.
- **Small p is a robust choice.** p0 = 0.1 and 0.5 beat base on every seed at both
  training lengths, except one seed of p0 = 0.5 at 128. With 512-step training their
  error is still about flat or falling at 4096, 8x the training length.

## Overall conclusion

For a GDN trained on short histories, the write-strength schedule beta_t ~ t^-p is almost
unconstrained by training: the training loss is the same for every p, and gradient
descent moves p by only about 0.05-0.2 from where it starts. Yet long-history error varies
by more than 50x depending on that start (0.26x to 25x base at 4096). So p has to be
set by design. The right value depends on the head's fading: with alpha < 1, a slow
decay (p about 0.1-0.5) works; 1/t (p = 1) works only when alpha = 1 (`rls`).
