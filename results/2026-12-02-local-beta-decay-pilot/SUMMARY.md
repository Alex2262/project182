# Shrinking the GDN's write strength over time: summary of experiments (2026-12-02 to 12-04)

Detailed tables and per-seed numbers: [`README.md`](README.md).
Code: `scripts/local_beta_decay_pilot.py`, `scripts/run_p_init_and_training.sh`.

## 1. The question

The main project question asks whether recurrent forecasters keep learning as they see a
longer series. On AR(1), a GDN trained on short histories stops improving soon after its
training length. Its error then sits on a plateau or rises, while the Bayes predictor's
error keeps falling roughly as 1/t. We wanted a falsifiable explanation for that plateau
in terms of the gates alpha (fading) and beta (write strength), one that also says how to
change the GDN.

## 2. Hypothesis

**LMS view of the delta rule.** The GDN update `S <- alpha (I - beta k k^T) S + beta v k^T`
is online least-squares regression with step size beta and forgetting alpha. Classical
adaptive filtering says that a *constant* step size leaves an error floor proportional to
the step size (LMS misadjustment). The Bayes / recursive-least-squares (RLS) estimator
avoids that floor by shrinking its step size like 1/t.

Two parts:
1. The plateau is a step-size floor. The GDN keeps writing with roughly the same strength
   no matter how much it has already seen.
2. Short-history training never teaches the model to shrink its writes. The gates do not
   see position, and the training loss on short histories hardly depends on what happens
   at long ones.

Prediction: building in a schedule `beta_t <- beta_t * min(1, T0/t)^p` should let a model
trained on short histories keep improving well past its training length.

## 3. What we did

**a. Checks on existing results (no new training).**
- Is the 512-trained GDN just a 512-step-window Bayes predictor? No. Replaying only the
  latest 512 steps gives worse error (about 5.1e-4) than the full-history GDN (about
  3.9e-4). Overfitting from parameter count is also implausible: training data is fresh
  every step. It is better described as failing to generalize to longer histories.
- **The simplest form of the hypothesis is falsified.** Across 27 adapted models, raw
  beta barely predicts long-history error (r = 0.13). Per-position gate logs show beta is
  flat across positions (within 5%). This shifted the hypothesis to an *effective* step
  size (beta together with key geometry and alpha) and to directly testing a built-in
  decay.

**b. Training pilot on a laptop** (Apple M4 Pro, MPS, torch 2.10).
- Model: GDN with 4 layers, width 128, 4 heads.
- Training: AR(1) histories of 128 steps (and 512 in one follow-up), 2,500 steps of Adam.
- Every arm shares the same data and starting weights within a seed. 3 seeds per arm.
- Evaluation: 512 dev series out to 4,096 steps, compared with the exact Bayes predictor.
- Training loss was the same in every arm (about 0.258 at 128, about 0.253 at 512), so
  any difference only shows up beyond the training length.

| Arm | Change |
|---|---|
| base | unmodified GDN |
| split | half the heads: beta ~ 1/t (p = 1); alpha unchanged |
| slow | half the heads start at alpha ~ 0.999 (a teammate's slow-head idea); no beta decay |
| combined | slow and split together (completes the 2x2) |
| learned / learned2 / learned05 / learned1 | p learnable per head, starting at 0.02 / 0.1 / 0.5 / 1.0 |
| rls | half the heads: alpha fixed at exactly 1 **and** beta ~ 1/t |

## 4. Results

Error at 4,096 steps relative to base, by seed (s0 / s1 / s2). Below 1 is better than base.

**128-step training:**

| Arm | 4096 / base | Behaviour past 128 steps |
|---|---|---|
| learned (p0 0.02) | 0.84 / 0.81 / 1.00 | little change from base |
| **learned2 (p0 0.1)** | **0.26 / 0.48 / 0.53** | keeps improving to about 2k steps, flat after |
| learned05 (p0 0.5) | 0.44 / 1.21 / 0.82 | improves to about 1k, then rises |
| learned1 (p0 1.0) | 17 / 25 / 15 | breaks down after about 256 |
| **rls (alpha = 1, 1/t)** | **0.32 / 0.39 / 0.39** | keeps improving to about 2k steps |
| split (1/t, alpha < 1) | 7.7 / 7.7 / 4.2 | breaks down |
| slow (alpha init only) | 0.83 / 1.30 / 2.17 | inconsistent |
| combined (slow + 1/t) | 3.0 / 5.0 / 5.1 | breaks down |

**512-step training:**

| Arm | 4096 / base | p after training |
|---|---|---|
| learned2 (p0 0.1) | 0.48 / 0.55 / 0.59 | 0.13 |
| learned05 (p0 0.5) | 0.36 / 0.72 / 0.54 | 0.50 |
| learned1 (p0 1.0) | 8.8 / 15 / 17 | 0.97 |

Mean errors at 4,096 for reference:

| Training length | Bayes | base | Best arm |
|---|---|---|---|
| 128 steps | 6.6e-5 | 2.35e-3 | rls 8.5e-4 |
| 512 steps | 6.6e-5 | 7.45e-4 | learned05 3.8e-4 |

## 5. Answer

1. **Yes: shrinking writes over time lets the GDN keep learning past its training length.**
   With a suitable schedule, a model trained on 128 steps keeps improving to about 2,000
   steps (16x its training length). Its error at 4,096 falls to 0.26-0.59x base on every
   seed. This supports the step-size explanation of the plateau.
2. **The schedule must match the forgetting rate.** 1/t writes are only correct when the
   memory does not fade (alpha = 1); that is the `rls` arm, the most consistent one. With
   alpha < 1, 1/t writes become too small to replace what fades, the memory drains, and
   error grows (`split`, `combined`, `learned1`). With alpha < 1, a slow decay
   (p about 0.1-0.5) works.
3. **Training does not find p; its starting value does.** The training loss is the same
   for every p. Gradient descent moves p only about 0.05-0.2 from its start, toward the
   middle. Training on 4x longer histories (512) does not change this. Yet the starting
   value of p changes error at 4,096 by more than 50x. Longer training histories only
   delay the breakdown when p is too large (to about 2x the training length).
4. **A slow-fading head alone does not help.** Starting heads at alpha ~ 0.999 without
   shrinking the writes was inconsistent (0.8-2.2x base). A head that barely fades but
   keeps writing at full strength stays noisy. Slow fading needs shrinking writes to go
   with it.

## 6. Significance

- **It gives a mechanism for the project's main question.** The GDN stops learning on long
  histories because its effective step size stays roughly constant. That is a known
  failure of constant-step online regression, not a lack of memory. The fix is known too:
  a 1/t step paired with no forgetting, which is what RLS does.
- **It shows a blind spot in training.** The parameter that matters most for long-history
  error is one the training loss on short histories cannot see. Making the model
  configurable is not enough; the schedule has to be built in (an inductive bias), or
  trained on a signal that covers long histories.
- **It gives a concrete design rule for GDN variants used in short-training,
  long-deployment settings:** add a position-dependent write decay; give the decaying
  heads alpha = 1 (or tie p to alpha); start p small (about 0.1) if it is learnable. It
  also links GDN to RLS-style layers (Mesa layer, Longhorn). Those layers effectively
  build in the shrinking step.
- **It refines a teammate's proposal.** Initializing slow-decay heads is not enough on its
  own; it works when combined with shrinking writes (`rls`).

## 7. Caveats

- Small model (4x128) on a dev evaluation set, not the canonical `ar1_comparison_v1`
  cohort or the 4x256 models. 3 seeds per arm.
- Even the best arms are 6-13x Bayes at 4,096. The fix removes much of the gap, not all of
  it. The heads without decay still fade at full write strength.
- AR(1) is stationary. If the series changes over time, shrinking writes to zero could
  make the model too slow to adapt, so there is a trade-off we have not tested.
- The pure-PyTorch GDN, not the FLA kernel. Run on a laptop.

## 8. Next steps

1. Combine alpha = 1 with p about 0.5 on the decaying heads, which may be more robust than
   `rls`. Also try an RLS-style decay on all heads.
2. Run the best arms (`rls`, `learned2`) at 4x256 on the canonical cohort, out to 64k, on
   the cluster.
3. Tie p to alpha, or learn p from a signal on longer histories (for example an auxiliary
   loss at a longer length), so that training can choose it.
4. Test the shrinking-write variants on a series whose dynamics change partway through.
