# Forecast decay ablations at full scale: results (2026-12-07)

## Question
GDN updates its state with constant write strength β and fade α. In LMS terms, a constant step size means the error stops falling after a while: it hits a floor set by the step size (misadjustment). The Bayes-optimal learner instead shrinks its step like 1/t and never forgets. We tested whether decaying β and/or α over time closes the long-history gap, applied in two ways:
- **A.** At test time, on Alex's frozen 4×256 GDN checkpoints (seeds 185, 186, 188).
- **B.** Trained in from the same initialisation and data.

Schedule: g(t) = min(1, T0/t)^p, applied as β' = g·β and log α' = g·log α. The "α=1" conditions turn fading off entirely.

## Setup
- **Model and training:** 4-layer, 256-dim GDN (4 heads per layer), 2500 training steps on AR(1) streams.
- **Evaluation:** 2048 test series, MSE vs the oracle at histories from 512 to 65,536. All numbers are the mean over 3 seeds, as a ratio to the unmodified model (lower is better).
- **Test-time T0 and p:** chosen separately for each condition on a separate dev cohort (T0 ∈ {256, 512, 1024}, p ∈ {0.5, 1}), then locked before the test cohort was evaluated.
- **Trained arms:**
  - Schedule on half the heads (heads 0–1 of 4), with T0 = 16 and p = 1.
  - `learned2` puts the schedule on all heads and learns a separate p per head, with T0 fixed at 16.
  - Each arm is compared with a `base` model retrained on the same hardware and data.

## A. Test-time schedules on frozen models

| Condition | 2k | 8k | 16k | 65k |
|---|---|---|---|---|
| `coupled_eq`: β and α both scaled, all heads (T0=1024, p=0.5) | 0.86 | 0.71 | 0.70 | 0.78 |
| `beta_only`: β scaled, all heads | 1.04 | 2.6 | 3.3 | 7.5 |
| `alpha_slow_only`: α scaled, all heads | 1.2 | 5.0 | 8.4 | 20 |
| `alpha1_only`: α set to 1 | 29 | 112 | 132 | 188 |
| `beta_alpha1`: β scaled and α set to 1 | 16 | 24 | 25 | 30 |
| `beta_only`, slow head only (seed 185 only) | 0.75 | 0.55 | 0.53 | 0.57 |

**Takeaway:**
- Decaying β and α *together* gives a free 20–30% improvement with no retraining.
- Decaying either one alone, or turning fading off, breaks the frozen model badly.
- The gain is not uniform across seeds. At 65k, seed 185 gets slightly worse (1.25×), while seeds 186 and 188 improve (0.45 and 0.64).

## B. Schedules trained in (ratio to retrained `base`)

| Arm | 2k | 8k | 16k | 65k |
|---|---|---|---|---|
| **`coupled_train`**: β and α scaled | 0.56 | 0.31 | 0.26 | **0.23** |
| `rls`: β scaled, α set to 1 | 0.62 | 0.49 | 0.51 | 0.60 |
| `learned2`: β scaled, p learned | 0.95 | 1.10 | 1.19 | 1.51 |
| `alpha1_only`: α set to 1 | 0.91 | 3.1 | 6.3 | 18 |
| `split`: β scaled only | 4.8 | 29 | 36 | 48 |

**Takeaway:**
- Training with the coupled schedule cuts long-history error about 4× (per seed at 65k: 0.29, 0.19, 0.22).
- Unlike the base model, its error keeps falling as history grows:

  | | 8k | 65k |
  |---|---|---|
  | Base | 4.2e-4 | 4.2e-4 |
  | `coupled_train` | 1.2e-4 | 9.8e-5 |
  | Transformer | 6.4e-5 | 4.6e-5 |
  | Bayes | 2.6e-5 | 3.8e-6 |

  So it still sits about 2× above the Transformer and about 25× above Bayes.
- `rls` helps, but its error rises again after 8k.
- In `learned2`, p barely moved from its initial 0.1 (final 0.10–0.11). With T0 fixed, gradient descent did not discover the decay.

## C. Checks
- **Pre-registered confirmation (an untouched cohort):** results reproduce. At 65k: `coupled_train` 0.25, `rls` 0.64, test-time `coupled_eq` 0.78, retrained `base` 1.01.
- **Stacking a test-time schedule on a trained arm:**
  - `rls` improves from 0.60 to 0.47.
  - `coupled_train` gets slightly worse, from 0.23 to 0.29.
- **Regime shift (the AR coefficient changes at step 8192):** the expected LMS trade-off appears. Lower misadjustment means slower tracking.

  | | 4096 steps after the switch | 24,576 steps after the switch |
  |---|---|---|
  | Base | 5.6e-4 | 4.1e-4 |
  | `coupled_train` | 7.0e-2 | 8.1e-3 |
  | `rls` | 6.8e-2 | 1.3e-2 |

  The test-time `coupled_eq` also recovers more slowly (2.8e-3 at 4096 steps after the switch).

## Bottom line
- Treating GDN as an LMS filter and shrinking its step size and forgetting **together** over time cuts long-context error about 4× when trained in, and about 1.3× as a test-time patch.
- Coupling is essential: decaying β alone or α alone is worse than doing nothing.
- The cost is slow adaptation when the data distribution changes. A practical version would need a way to reset or adapt the schedule.

## Caveats
- **Gate path:** to make scheduled α exact, every condition computes the gate outside FLA's fused kernel. This changes baseline predictions by about 0.2% vs the original in-kernel path (a control row is included).
- **When α=1 starts:** the test-time α=1 conditions switch on after T0, as in Dhruv's version. The trained α=1 arms use α=1 from step 1.
- **Training-data hashes:** they match Alex's for seed 186 but not for seeds 185 and 188. The retrained base matches Alex's checkpoints within 0.6% at every history, so the effect is negligible.
- **Selected-head condition:** it was defined only for seed 185 (heads chosen by Alex and Avy), so that row is a single seed.
- **Not done:** no cross-check against a separate implementation of the decay layer.
- **Scale:** only 3 seeds, and seed-to-seed spread is large for the test-time conditions.

## Figures
- Test-time grid: ![A](A_test_time_grid_mean.png)
- Train-time arms: ![B](B_train_time_arms_mean.png)
- Comparison: ![C](C_comparison_mean.png)

Each figure also has a per-seed version (`*_by_seed.png`), and every figure has a PDF.

## Layout
- **`summary.json` and `metrics.csv`:** all ratios and MSE rows, built by `scripts/decay_ablation/summarize.py`.
- **Planning and selection:**
  - `resolved_plan.json`: the frozen plan.
  - `locked_test_time.json`: the dev-selected T0 and p.
  - `jobs/`: the job specs that were run.
- **Experiment A:**
  - `dev/base_s*/`: the dev-cohort sweep used to lock T0 and p.
  - `canonical/base_s*/`: the canonical test-time grid on Alex's checkpoints (results, predictions, reference).
- **Experiment B:** `train/<arm>_s<seed>/` holds each trained arm's manifest, log, canonical predictions and a snapshot of the source files used. Checkpoints (`*.pt`) are not committed.
- **Experiment C:**
  - `stack/s*/`: trained arm plus test-time `coupled_eq`.
  - `confirmation/s*/`: the pre-registered confirmation cohort (93093003).
  - `diagnostics/audit_s*/`: state and readout norms for Alex's base and the trained arms.
  - `audit/base_s*/`: the same audit for every locked test-time condition on Alex's base.
  - `diagnostics/shift_s*/`: the regime-shift test.
- **Hook exactness checks:** `check_random_init.json` and `check_alex_s185.json`.
- **`train_failed_hashassert/`:** first attempts of `base` seeds 185 and 188. They crashed on a data-hash assertion and were rerun after the code changed to record the hash instead.

## Reproduce
- **Code:**
  - `src/forecast_decay_schedule.py`: the β and α schedule hooks.
  - `src/forecast_decay_ablation.py`: check, train and eval.
  - `src/forecast_decay_diagnostics.py`: audit, shift, and eval with stacking.
- **Slurm jobs:** `scripts/decay_ablation/`, built by `make_plan.py`, `lock_and_canonical.py` and `make_diag_jobs.py`.
- **Hardware:** 4 × RTX A4500.
- **Base checkpoints:** Alex's `alex_gdn512_checkpoints.zip`, verified with `sha256sum -c alex/SHA256SUMS`.

