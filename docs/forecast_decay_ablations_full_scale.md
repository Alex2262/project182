# Full-scale write/fade decay ablations: handoff for a cluster session

Written 2026-12-07. Read this whole file, then `AGENTS.md`, before writing any code. Build a plan and check it with the user before any GPU job runs.

## 1. Goal

The project question is whether a recurrent forecaster keeps improving as it sees a longer AR(1) series. On the canonical cohort, a GDN trained on 512-step histories plateaus near 3.9e-4 MSE from about 2k steps out to 64k. The Transformer keeps improving, to 4.6e-5 at 64k.

The working explanation is the LMS view:

- The GDN update `S <- alpha (I - beta k k^T) S + beta v k^T` is an online average.
- `beta` is the step size, or write strength. `alpha` is a leak, or fade.
- A constant total forgetting rate gives a fixed memory window, and so a fixed error floor.
- The Bayes forecaster behaves like a 1/t step with no forgetting, which is a running average over all history.

There are two kinds of fix:

- **Test-time fix.** No training. Scale both write strength and fading by the same factor `g(t) = min(1, T0/t)^p`:
  - `beta' = g * beta`
  - `log alpha' = g * log alpha`, which is the same as `alpha' = alpha^g`

  This keeps the equilibrium ratio `beta / (1 - alpha)`, so the state norm stays close to what the readout was trained on. Memory length then grows like t.
- **Train-time fix.** Build the schedule into training.

So far each fix has only been tested at small scale, and in separate experiments that can't be compared with each other. This handoff covers running both at full size on the same models.

**Deliverables:**

- **A. Test-time grid.** The full 3 × 2 grid of test-time conditions on frozen full-size checkpoints. This includes the two ablations nobody has run yet.
- **B. Train-time arms.** Full-size train-time arms trained from the same initial weights and data as the base models.
- **C. Comparison.** "base + test-time fix" against "trained with the fix", on one cohort, with seed-paired comparisons.

## 2. What is already known

All of these results are small-scale, or full-size but beta-only.

| Who | Model | Result |
|---|---|---|
| Avy | 4×128, trained at 128 steps, test-time | `beta *= T0/t` on the 6 slow-fading heads only cut error at 2,048 by 61 to 66%. On noticeably fading heads it made things worse. With `alpha = 1` it was also worse. |
| Dhruv | 2×64, trained at 128 steps, test-time, all heads, T0 = 64, p = 1 | `coupled_eq` cut error at 2,048 by 57.9% on every seed. `beta_only` was +214% and `beta_alpha1` was +290%. State-norm audit: `beta_only` drains the state (−58% norm). `beta_alpha1` drifts above the trained norm. `coupled_eq` stays bounded. After a regime shift it adapts 35.7× slower. |
| Alex | **4×256, fixed-512, canonical cohort to 64k**, test-time, beta only | `results/2026-12-02-gdn-beta-schedules/`. Beta decay on all heads made every seed worse (mean 64k MSE 2.36e-2 versus 4.19e-4). Beta decay on selected heads only helped seed 185 (−43%). The other seeds selected no heads. **`coupled_eq` and the alpha variants were never run at full size.** |
| Prarthan | 4×128, trained at 128 and 512 steps, **train-time**, dev cohort seed 777001 to 4,096 | `results/2026-12-02-local-beta-decay-pilot/` and `SUMMARY.md` there. Error at 4,096 relative to base: `rls` (half the heads with `alpha = 1` and 1/t beta) 0.32 / 0.39 / 0.39. `learned2` (learnable p, starting at 0.1) 0.26 / 0.48 / 0.53. `split` (1/t beta with `alpha < 1`) 4 to 8× worse. Training loss is the same for every arm. Training barely moves p. |

The open claim from the train-time work is "only no fading plus 1/t beta works; each change alone hurts." It isn't fully tested yet. Beta alone (`split`) is tested. `alpha = 1` alone (constant beta) was never trained: the pilot's `slow` arm only started alpha near 0.999.

## 3. Models and data: the canonical setup

**Architecture:** the GDN from `src/forecast_reference.py` (`ReferenceForecaster`, FLA backend):

- 4 layers, width 256, 4 heads
- key dim 64, `expand_v` 2.0, MLP width 768, chunk 64
- bf16 autocast, fp32 weights

**Training recipe:** the "fixed-512" baseline (`results/2026-11-25-fixed512-baseline-three-seeds/README.md`):

- 512-step histories, effective batch 256 (4 microbatches of 64), 2,500 Adam steps
- peak LR 1e-4, warmup over 8.192M positions from 0.1× peak, cosine decay to 1e-5
- gradient clip 1.0, no weight decay
- Training code: `src/forecast_fixed512_train.py` and `src/forecast_fixed512_data.py`. Seed 187 took about 610 s on one H100.

**Base checkpoints** used by Alex's beta-schedule run, seeds 185/186/188. The paths and SHA256 hashes are in `results/2026-12-02-gdn-beta-schedules/resolved_plan.json`:

- `/artifacts/forecast_reference_train/alex_261125_gdn512_lr_170042_r05_b256_lr0.0001_s185/state_step_2500.pt`
- `/artifacts/forecast_reference_train/alex_261125_gdn512_lr_170042_r06_b256_lr0.0001_s186/state_step_2500.pt`
- `/artifacts/forecast_reference_train/alex_261126_gdn_endpoint_seeds_152610_l512_gated_deltanet_s188/state_step_2500.pt`

These are on **Alex's personal Modal volume** `project182-artifacts`, under profile `alexander-tian`. They are not in Git. Ask the user how to get access. The options are:

1. Alex copies the three files to the cluster. Verify the SHA256 hashes.
2. Alex runs the jobs on Modal himself. `scripts/modal_beta_schedule.py` is the template.
3. Retrain the three base models on the cluster. Each run's exact config is in `results/*/raw/<run>/manifest.json` (`config.training`, including `seed` and `effective_data_seed`).

Option 3 is about 30 GPU-minutes and keeps the study self-contained. Part B needs that retraining code anyway. **Default: option 3.** If the original checkpoints become available, also check that the retrained base reproduces the original predictions.

**Evaluation cohort.** `config/evaluation/ar1_comparison_v1.json`:

- 2,048 series, seed 93090003
- nested prefixes 512, 1k, 2k, 4k, 8k, 16k, 32k, 64k
- verified reference-array hashes

Follow `AGENTS.md`:

- Generate each series once and evaluate nested prefixes.
- Use identical queries for every model.
- Verify the hashes before combining results.

This cohort has been inspected many times. **Do not tune T0 or p on it.**

**Cohorts for tuning and confirmation:**

- **Dev cohort for choosing T0 and p:** a new seed nobody has used, for example 512 series through 16k. Write the seed into the plan before running anything.
- **Head-selection cohort, if used:** seed 93091003, 32 series, the same as Alex's run.
- **Final confirmation:** a separate cohort that nobody has opened. Run it once, at the end, on the locked winning configs only.

## 4. Experiment A: test-time 3 × 2 grid on frozen base models

Apply to all heads, following Dhruv's locked choice. As a secondary check, also run the Alex/Avy selected-slow-heads variant.

| | beta constant | beta × g(t) |
|---|---|---|
| alpha unchanged | `baseline` | `beta_only` |
| alpha slowed, `alpha^g(t)` | **`alpha_slow_only`** (new) | `coupled_eq` |
| `alpha = 1` | **`alpha1_only`** (new) | `beta_alpha1` |

The two new cells are the ablations the team asked for. The prediction is:

- `alpha1_only` overfills the memory relative to the trained norm, so it gets worse.
- `alpha_slow_only` also overfills, but more slowly.

If either new cell matches `coupled_eq`, the "preserve the equilibrium norm" story is wrong. Report that directly.

**Parameters:**

- Training length is 512, so sweep `T0 ∈ {256, 512, 1024}` and `p ∈ {0.5, 1.0}`, on the dev cohort only.
- Choose one (T0, p) per condition by dev MSE at the longest dev history.
- Then evaluate the full grid once on `ar1_comparison_v1` with those locked values.

**Diagnostics.** Run these on the head-selection cohort, not the evaluation cohort. Both are cheap.

1. A state-norm audit: `||S_t||_F` and readout norm `||S_t q_t||` per condition, at 512 / 2k / 8k / 32k. This repeats Dhruv's table at full size.
2. A regime-shift check: switch the AR slope partway through the series, using Dhruv's H2b setup. Use it only for `coupled_eq` and the best train-time arm.

## 5. Experiment B: train-time arms at full size

For each seed, train with the **same initialization and the same data stream** as the base model. Checks:

- The schedule code must not consume RNG.
- The training-data hash must match base.
- Step-0 loss must match base exactly.

The heads that get the schedule are **the first half of the heads in every layer** (heads 0 and 1 of 4), the same as the pilot. `learned2` is the exception: it applies to all heads. T0 = 16 as in the pilot, with positions counted within each training sequence.

| Arm | Schedule on its heads | Purpose |
|---|---|---|
| `base` | none | reference; retrain it (see section 3) |
| `split` | `beta *= min(1, T0/t)`; alpha learned as usual | beta alone |
| `alpha1_only` | `alpha = 1`; beta constant | alpha alone (**never run before**) |
| `rls` | `alpha = 1` **and** `beta *= min(1, T0/t)` | the arm that worked in the pilot |
| `coupled_train` | coupled `g(t)` on beta and log alpha, p = 1 | the test-time fix, trained in |
| `learned2` | `beta *= min(1, T0/t)^p` on all heads, p learnable per head starting at 0.1 | design rule from the pilot |

Notes on the arms:

- **`learned2`:** parameterize p directly, as `p_direct` clamped at 0 or above. Don't use softplus: in the pilot, softplus made p train about 50× slower. Log p every 100 steps.
- **Evaluation:** evaluate every arm on `ar1_comparison_v1` to 64k. At test time, use the **same schedule it was trained with**.
- **Scope:** 6 arms × 3 seeds = 18 runs, with `base` shared with Experiment A. If compute is tight, the minimum set is `base`, `split`, `alpha1_only`, `rls`.

## 6. Experiment C: the comparison that answers the question

For each seed, on the same cohort and the same queries, at every history, compare:

- `base` (frozen)
- `base + coupled_eq` (Experiment A)
- `rls` and `coupled_train` (trained in)
- Bayes and the Transformer reference. The Transformer uses canonical seeds 185/186/187, so label it clearly.

Report per-seed ratios to base, and the means.

**Optional fourth cell:** apply the test-time `coupled_eq` on top of the `rls` and `coupled_train` models. This shows whether training with the fix and adding the test-time fix stack, or are redundant.

**Why both fixes matter for the write-up.** The test-time fix is the practical result. The train-time result isolates the LMS mechanism from the out-of-distribution confound. If a model trained with no fading and 1/t writes generalizes past its training length, the readout is never asked to handle a state norm it hasn't seen. So the gain is attributable to the step-size schedule itself.

## 7. Implementation notes

- **Reuse the existing beta hook.**
  - `src/forecast_beta_schedule.py` has a `b_proj` forward hook with exact logit rescaling (`rescale_beta_logits`).
  - It counts positions globally across evaluation chunks and resets them per series batch. Keep that behavior.
- **Alpha needs a per-position hook.**
  - FLA computes `log alpha = -exp(A_log) * softplus(a_proj(x) + dt_bias)`. See `naive_gdn_gate` in `src/forecast_alpha_intervention.py`.
  - Check that FLA 0.6.0 computes it this way and doesn't use a fused gate path.
  - To get `log alpha' = g * log alpha`, hook `a_proj` and return `raw' = softplus_inv(g * softplus(raw + dt_bias)) - dt_bias`, computed in fp32.
  - For `alpha = 1`, softplus must be 0. Don't take `softplus_inv(0)`, which is −inf. Patch the gate, or set it to exactly 0 another way, and check that `alpha == 1` holds exactly.
  - Don't use the `A_log` trick in `forecast_alpha_intervention.py`. It applies one factor to every position.
- **Required checks before any real run:**
  - With `g ≡ 1`, the hooks must reproduce the original predictions exactly.
  - Every condition must match baseline before its turn-on point.
  - Parameter hashes must be unchanged for the test-time runs.
  - For train-time, compare the hooked model against the pure-PyTorch `DecayDeltaMixer` in `scripts/local_beta_decay_pilot.py` on a short sequence. Small differences are fine (bf16 versus fp32, and FLA's delta rule versus the pilot's chunked solve). Large ones are a bug.
- **Training-time hooks** must be differentiable. `rescale_beta_logits` is. For `learned2`, register p as a model parameter so it's in the optimizer and the checkpoint.
- **GPU:** CUDA only. FLA Triton kernels are pinned in `scripts/modal_beta_schedule.py`: torch 2.10.0 (cu128), flash-linear-attention 0.6.0, fla-core 0.6.0, triton 3.7.1, numpy 2.2.6, scipy 1.16.3. Match those versions.

## 8. Compute estimate

| Job | Estimated cost |
|---|---|
| Retrain 3 base models | about 30 min on H100 |
| Experiment B: 15 more training runs | about 2.5 to 4 h on H100. Hooks add some overhead; run seeds in parallel if more GPUs are available. |
| Experiment A: dev sweep + 6 conditions × 3 seeds on 2,048 series to 64k | under 1 h. Alex's 15 beta-schedule conditions took 429 s on one A100. |
| Experiment B evaluations + diagnostics | about 1 h |

Total: about one GPU-day at most, and less with parallel seeds. Before launching, give the user a resource plan: GPU type, time cap, no automatic retries. This repo's convention is an approved `resolved_plan.json`; see `config/evaluation/beta_schedule_approved.json`.

## 9. Outputs: follow repo conventions

- Put everything in `results/2026-12-DD-<short-name>/`. Follow the layout of `results/2026-12-02-gdn-beta-schedules/`:
  - `README.md` with setup, results tables and caveats
  - `metrics.csv` with per-seed, per-condition, per-history rows
  - `summary.json` and `resolved_plan.json`
  - PNG and PDF figures for the mean and per-seed views
  - `raw/` with prediction `.npz` files, the reference, and source snapshots
- **No checkpoints in Git.** Record their paths and SHA256 hashes in the manifest.
- Add a one-line entry at the top of `results/README.md`.
- In the README, report the cohort seed and hashes, the locked T0/p values and how they were chosen, and which baseline each comparison is paired against.

## 10. Decisions to confirm with the user before running

1. Checkpoint access: retrain, or get Alex's files (section 3).
2. The dev cohort seed and the untouched confirmation cohort seed.
3. Whether the train-time arms use half the heads (the default here) or all heads.
4. The GPU budget, and whether to run the minimum set of arms or all six.

## 11. File pointers

- Protocol: `AGENTS.md`, `config/evaluation/ar1_comparison_v1.json`
- Model: `src/forecast_reference.py`, `src/forecast_models.py` (the pure-PyTorch GDN used by the pilot)
- Training: `src/forecast_fixed512_train.py`, `src/forecast_fixed512_data.py`, `src/forecast_data.py`
- Test-time beta hook and head selection: `src/forecast_beta_schedule.py`, `scripts/modal_beta_schedule.py`, `scripts/fetch_beta_schedule.py`, `scripts/summarize_beta_schedule.py`
- Gate logging: `src/forecast_alpha_intervention.py`, `src/forecast_memory_diagnostics.py`
- Train-time pilot: `scripts/local_beta_decay_pilot.py` (`DecayDeltaMixer`, all arm definitions), `results/2026-12-02-local-beta-decay-pilot/README.md`, `SUMMARY.md`, `results/2026-12-03-p-init-and-training/`
- Prior full-size test-time result: `results/2026-12-02-gdn-beta-schedules/README.md`
- Baseline recipe: `results/2026-11-25-fixed512-baseline-three-seeds/README.md`
