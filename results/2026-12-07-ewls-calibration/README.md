# EWLS calibration and state-norm interventions (2026-12-07)

GDN test-time error has two features past the training length T: a **plateau**, then a **late rise**.
The working explanation has two parts.
1. **Plateau (stationary):** the state acts like exponentially weighted least squares (EWLS) with an effective
   memory 1/(1-lam), i.e. a Kish effective sample size N_eff = (1+lam)/(1-lam) (Appendix A convention).
   Its error levels off near sigma^2/N_eff = sigma^2 (1-lam)/(1+lam) and cannot rise.
2. **Rise (non-stationary):** past T, part of the state keeps growing into a range never seen in training,
   and that growth causes the error to rise.

These experiments test each part with a known or intervened-on memory, rather than fitting it after the fact.

Code: `scripts/ewls_calibration/ewls.py` (subcommands `train`, `gdn`, `clamp`, `heads`, `analyze`),
`scripts/ewls_calibration/clamp_alex.py`; jobs via `run.sbatch` (CPU) and `clamp_alex.sbatch` (GPU).
Logs are in `logs/`.

**Setup.** AR(1) with theta ~ U[-0.95, 0.95] and sigma = 0.5. Eval on the dev cohort (seed 777001, 512 series,
length 4096), MSE vs the oracle theta*y. This is not the canonical `ar1_comparison_v1` cohort, except in the Alex section.
All small-model runs are on CPU (the A4500s were allocated): about 110 s of training plus 20 s of eval per run.

---

## E1: Calibration with a fixed lam (`runs/mem*_T128_*`, `e1_calibration.png`)

**Motivation.** If the plateau is an EWLS effect, a network whose memory we *impose* should reach the EWLS error
for that memory. Nothing is fitted, but no numerical tolerance was written down beforehand. If it fails, the part-1 story fails.

**Model.** One mixing layer, S <- lam*S + k v^T, with a constant lam, no delta term, no gates and no short conv.
Every stored sum therefore carries weight lam^(t-i). A per-token MLP sits before the layer and another after it.
Width 64, 4 heads, 1,500 steps, T = 128.
Memory 1/(1-lam) in {8, 32, 128, 512, 2048}, 3 seeds each.
**Reference.** EWLS-Bayes: the bounded-uniform posterior mean computed from the lam-discounted sums on the same
series. The closed form sigma^2(1-lam)/(1+lam) agrees with it only roughly: individual histories deviate more (at memory 8, 1.11-1.90e-2 against 1.67e-2).

| memory | model / EWLS at h=128 | 512 | 1024 | 4096 |
|---|---|---|---|---|
| 8 | 0.77 | 0.84 | 0.93 | 0.78 |
| 32 | 1.00 | 1.03 | 1.09 | 0.92 |
| 128 | 1.17 | 1.29 | 1.48 | 1.24 |
| 512 | 1.19 | 1.76 | 2.65 | 2.40 |
| 2048 | 1.19 | 1.84 | 3.27 | 5.07 |

The three seeds agree within about 10%.

**Interpretation.**
- When memory is below T, a trained network sits on the EWLS curve for its memory. Part 1 holds in the clean case.
  At memory 8 it does about 20% *better*, because it can store more statistics than the two EWLS sums.
  EWLS is therefore a reference, not a strict bound.
- When memory is at or above T, the error keeps **falling** past T, but more slowly than EWLS, so the gap widens.
  It **never rises**, even though the state norm grows about 14x past its value at T (memory 2048).
  State growth alone does not produce a rise.

## E2: Memory vs training length (`runs/mem{32,128,512}_T{64,256}_s0`, `e2_memory_vs_T.png`)

**Motivation.** Separate the two axes. Part 1 says the plateau depends only on memory. Anything tied to
leaving the training range should move with T.

**Result.** The plateau at memory 32 is the same for T = 64, 128 and 256. For long memory the gap at 4096 shrinks
with T (memory 512: 2.99 / 2.24 / 1.89 for T = 64 / 128 / 256).

**Interpretation.** The plateau is set by memory, as part 1 predicts. The long-memory shortfall is a
training-range effect: the readout learned on t <= T extrapolates imperfectly to statistics accumulated over longer windows.

## E3: Pilot GDNs, gate memory and one-shot rescale (`gdn_probe.json`)

**Motivation.** Check whether GDN's own gates predict its plateau, and take a first causal test of part 2:
rescale the state once and see whether the rise moves.
**Models.** Pilot 4x128 GDNs `base_s0-2` (laptop pilot, T = 128), whose error rises from about 1.2e-3 at h=256 to 2.0-2.7e-3 at 4096.

**Result.**
- Delta-rule memory lam_eff = alpha*(1 - beta*(k_t . k_{t-1})^2) is under 93 steps in every head
  (the longest per seed is 93 / 85 / 66), and the gates are stationary over t. The plateau implies about 100-130.
- Rescaling all states once by x0.1 at t=1024 gives 14-17% lower error at 2048, gone by 4096.
  Rescaling by x10 at t=128 makes the error 3-5x worse for a while, then it recovers.

**Interpretation.** The gate-based memory matches the plateau in order of magnitude only; it is a crude proxy.
A one-shot rescale is inconclusive because the state grows back.

## E4: Per-step norm clamp (`clamp/*.json`, `clamp.png`)

**Motivation.** The stronger causal test of part 2. From t = T on, after **every** token, hold each
(series, layer, head) state norm at its own value at T. If the growth causes the rise, the rise should
disappear and the error should flatten near the plateau, **not** drop to Bayes. Run the same clamp on the
fixed-lam memory-2048 models as a control, where the growth is useful accumulation.
`cap` only scales down; `fix` sets the norm exactly; `none` (the same loop without rescaling) reproduces the chunked eval exactly.

| model | mode | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|
| GDN s0 | none | 1.22e-3 | 1.58e-3 | 1.95e-3 | 2.15e-3 | 2.65e-3 |
| GDN s0 | cap | 1.34e-3 | 1.58e-3 | 1.32e-3 | 1.33e-3 | 1.31e-3 |
| GDN s1 | none | 1.40e-3 | 1.51e-3 | 1.51e-3 | 1.82e-3 | 1.95e-3 |
| GDN s1 | cap | 1.54e-3 | 1.82e-3 | 1.40e-3 | 1.43e-3 | 1.42e-3 |
| GDN s2 | none | 1.25e-3 | 1.49e-3 | 1.93e-3 | 2.08e-3 | 2.44e-3 |
| GDN s2 | cap | 1.42e-3 | 1.65e-3 | 1.44e-3 | 1.39e-3 | 1.45e-3 |
| fixed-lam 2048 (3-seed mean) | none | 1.19e-3 | 8.79e-4 | 6.25e-4 | 4.65e-4 | 3.86e-4 |
| fixed-lam 2048 (3-seed mean) | cap | 1.35e-3 | 1.38e-3 | 1.36e-3 | 1.24e-3 | 1.08e-3 |

`fix` is within about 7% of `cap` everywhere.

**Interpretation.**
- In GDN, holding the norm removes the late rise. From 1024 on the curve is flat at 1.3-1.45e-3, near each seed's own
  minimum and far above Bayes (about 1e-4). The error at 4096 is 27-51% lower.
- In the fixed-lam control the same clamp makes the error about 3x worse. So the clamp is not a generic improvement:
  GDN's growth past T is specifically harmful, while plain accumulation is helpful.
- Readouts are RMS-normalised per head, so the norm cannot act through readout magnitude. It acts through the
  recurrence: the relative weight of new writes and the delta-rule k^T S correction.
  This also explains why E1 shows no rise even with large norms.
- **Not explained:** the bump at h = 256-512 survives the clamp. Something else drives that early part of the rise.

## E5: Which heads grow? (`head_growth.json`, no new runs)

**Motivation.** E3's delta-rule memory says no head remembers longer than 93 < T steps, so the simple
theory predicts no growth past T, yet some heads grow. Hypothesis: the delta rule erases only along the
current key direction, so directions orthogonal to the keys decay only by alpha, with memory 1/(1-alpha).

**Result** (48 heads, 3 seeds):
- **Rank correlation with growth (norm at 4096 / norm at 128):** Spearman 0.90 with 1/(1-alpha),
  0.52 with delta-rule memory, and -0.19 with beta.
- **Threshold at 1/(1-alpha) = T = 128:** 23 of the 27 heads above it grow by more than 1.2x, and 0 of the 21 below it do.
  Above 256, every head grows.

**Interpretation.** Which heads grow past T is predicted by alpha alone, with a threshold at the training length.
That gives an analytic handle on part 2's onset. The size of the growth is smaller than a pure alpha-decay
accumulator predicts (about 2x observed; the larger expected factor, 4-20x, is a hand estimate, not a computed one), so only part of each head's state lives in the
slowly decaying subspace. Modelling that fraction is the open step.

## E6: per-step clamp on Alex's 4x256 fixed-512 GDNs (`clamp_alex/`)

The headline models: T = 512, canonical `ar1_comparison_v1` cohort (2,048 series), histories 512 to 65,536, seeds 185/186/188.
The same `none`/`cap` clamp from t = 512, plus per-head state norms and gates for the E5 analysis at full scale.
Ran on RTX 4500 Ada GPUs (Slurm 59978-59980), about 27 min per seed.

### Pre-registered plateau prediction (written 2026-12-08, before these jobs ran)
The rule was chosen on the pilot GDNs (exploratory: within 3% / 3% / 30% for s0 / s1 / s2) and is applied **unchanged** here.
- **Formula:** plateau = sigma^2 (1 - lam*) / 2, approximately (sigma^2/2) [(1 - alpha) + E[beta c^2]] for the chosen head.
  sigma^2 is the **noise variance**: noise_std^2 = 0.25.
- **Per head:** lam_eff = mean over tokens t in [T/2, T) = [256, 512) and 256 series of alpha_t (1 - beta_t c_t^2),
  where c_t = k_t . k_{t-1} (l2-normalised keys after the short conv).
- **Head choice:** lam* = the largest lam_eff over all 4 layers x 4 heads (the longest-memory head).
- **Measured plateau:** mean of the `cap` (norm-clamped) MSE over histories 8192-65536.
  Secondary: the minimum of the unclamped (`none`) MSE over all histories.
- **Success:** the prediction is within a factor 1.3 of the measured plateau for each of the 3 seeds.
  Two of three is partial; fewer is a failure of the gate-based step. Step 1 (the formula given lam) is already supported by E1.

### Results (2026-12-08)

| seed | mode | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 | 65536 |
|---|---|---|---|---|---|---|---|---|---|
| 185 | none | 5.17e-4 | 3.25e-4 | 3.18e-4 | 3.36e-4 | 3.38e-4 | 3.99e-4 | 3.99e-4 | 4.14e-4 |
| 185 | cap | 5.17e-4 | 3.58e-4 | 3.89e-4 | 4.25e-4 | 4.10e-4 | 4.35e-4 | 4.19e-4 | 4.21e-4 |
| 186 | none | 5.57e-4 | 3.60e-4 | 3.76e-4 | 3.95e-4 | 3.55e-4 | 3.98e-4 | 3.90e-4 | 3.78e-4 |
| 186 | cap | 5.57e-4 | 4.21e-4 | 4.63e-4 | 4.50e-4 | 4.19e-4 | 4.61e-4 | 4.36e-4 | 4.66e-4 |
| 188 | none | 5.53e-4 | 3.74e-4 | 4.59e-4 | 4.71e-4 | 4.51e-4 | 4.70e-4 | 4.69e-4 | 4.65e-4 |
| 188 | cap | 5.53e-4 | 4.27e-4 | 5.02e-4 | 5.13e-4 | 4.99e-4 | 5.23e-4 | 4.89e-4 | 5.04e-4 |

Bayes falls from 4.8e-4 at 512 to 3.8e-6 at 65,536.

**Pre-registered plateau prediction: FAILED.**

| seed | longest delta-rule memory | predicted plateau | measured (cap mean, 8k-64k) | predicted / measured |
|---|---|---|---|---|
| 185 | 11.6 | 1.08e-2 | 4.21e-4 | 25.5 |
| 186 | 17.9 | 6.97e-3 | 4.46e-4 | 15.6 |
| 188 | 11.5 | 1.09e-2 | 5.04e-4 | 21.6 |

The plateau implies a memory 1/(1-lam) of about 0.125 / 4.5e-4, roughly 280 steps, i.e. Kish N_eff = sigma^2/plateau of about 500-780
(using the cap mean or the unclamped minimum). That matches the appendix's "N_eff of about 600 at T = 512". The delta-rule estimate alpha(1 - beta (k_t . k_{t-1})^2)
gives at most 18, because beta of about 0.2-0.6 and the consecutive-key overlap make every head look short-memory. The ~280 steps instead sit
in the range of the alpha-only memories 1/(1-alpha) (hundreds to thousands). Memory is carried in directions the
keys do not erase, so consecutive-key overlap is the wrong c. Step 1 (the formula given lam, E1) is not in question;
the gate-based estimate of lam is.

**Clamp: no rise removed; it hurts at every history.**
- These checkpoints barely rise: from their minimum to 64k the error grows +30% (185), +6% (186) and +24% (188).
  The rise in 188 is mostly over by 2048.
- Holding the norm at its t = 512 value raises the error by about 2-26% at every history past 512.
- State growth is small: most heads stay within 1.05x. Only 6 of 48 heads grow by more than 1.05x, and the largest is 2.1x.

**Which heads grow:** 5 of the 6 heads with 1/(1-alpha) > T = 512 grow by more than 1.05x, against 1 of the 42 below it.
Spearman is 0.47. The direction matches E5, with weaker growth and a weaker correlation.

**Interpretation.** At the headline scale, neither pilot result carries over.
(1) The rise is small, and holding the state norm does not remove it, so state growth is not the mechanism here.
(2) The gate-based plateau formula with the consecutive-key c is off by 16-26x.
The strongly rising curve cited for the headline (1.84e-4 at 2k to 18.7e-4 at 64k) comes from the 40k reference runs
(`2026-11-24-reference4x256-40k`), not these fixed-512 checkpoints. They are the models to test next.

## E7: Appendix A.4 validation routes (`kernel/*.json`, script `scripts/ewls_calibration/kernel.py`)

**Motivation.** Test the appendix chain (gates -> kernel -> N_eff -> floor) as A.4 specifies, with no fitting.
Write-up with proofs: `docs/appendix_a_formal.md`.
- **Route 1:** per-head gate matrix A = E[alpha] I - E[alpha beta k k^T] over tokens [64, 1024), with its eigenvalues rho_r and loadings.
- **Route 2:** Jacobian kernel w_j(n) = E[d yhat_j / d y_{j-n+1} * y_{j-n} * y_{j+1}], i.e. the gradient projected
  on the weighted-least-squares direction. Lags are averaged in log bins, and N_eff is the Kish value.
- **Route 3:** measured MSE vs sigma^2 / N_eff, with sigma^2 = 0.25 (noise variance).
Runs on CPU in 15 s to 7 min per model.

**Method check (fixed-lam models, known kernel lam^n): recovered closely.**

| model | quantity | measured | truth |
|---|---|---|---|
| memory 32 | Kish N_eff | 59-66 | 63 |
| memory 128 | Kish N_eff at h=128 / at h >= 1024 | 115 / 253-255 | 118 / 255 |
| memory 512 | Kish N_eff at h=512 / at h=4096 | 473 / 1023 | 473 / 1023 |
| memory 128 | Jacobian tail rate | 0.9923 | 0.9922 |
| memory 512 | Jacobian tail rate | 0.9981 | 0.9980 |

Route 3 on these models: the ratio is 0.85-1.18 at memory 32, as in E1. At memory 512 the ratio is 1.6-2.1 past T:
the kernel is exactly right, but the readout is inefficient past the training length.

**Pilot GDNs.** Route 3 ratio = measured / (sigma^2 / N_eff):

| h | 128 | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|
| s0 | 0.76 | 1.13 | 1.93 | 3.05 | 3.23 | 4.51 |
| s1 | 0.70 | 1.00 | 0.28 | 0.43 | 0.42 | 0.79 |
| s2 | 0.78 | 1.08 | 1.58 | 1.64 | 1.16 | 1.62 |

- **At the plateau minimum (h = 256),** sigma^2 / N_eff from the measured kernel predicts the error within 13% in all three seeds.
  This is a weak test of the plateau: N_eff is 178-231 there, close to its ceiling of 256, so a nearly uniform kernel would pass too.
- **At h = 128** it is 22-30% below the bound: small N_eff, shrinkage (formal Remark 4).
- **Past 512, the description by one fixed linear kernel (H2) breaks down.** N_eff changes non-monotonically with j. In s1 and s2 the weights
  on the oldest lags turn negative from j = 1023 on; in s0 they stay positive. (Lags 1-3 have mixed signs at every j, so
  normalising by lag 1 is not meaningful.) The measurement does not separate nonstationarity from projection error or noise. Seed 0's ratio climbs to 4.5 (error above the kernel's floor: the rise).
  Seed 1 drops **below** the bound (0.28-0.79), which Theorem 7 forbids if H2 held, so its measured "kernel" is not a valid
  linear description there. The projection also mixes numerator- and denominator-type pathways, and it is averaged over a.
- **Route 1 vs route 2 tail.** At j = 4095, the Jacobian tail memory is 258 / 194 / 140 steps. The slowest
  heavily loaded gate directions give 292 / 311 / 326, with the next ones at 177 / 162 / 174. The largest eigenvalues
  (unloaded) give 1,000-5,000, and the scalar shortcut gives under 93. So the tail is set by the slow **loaded** directions,
  within about 2x, as Claim 1 says. This is a consistency check, not a pre-registered test: "dominant" means the largest |gamma/(1-rho)|.
- **A.5 / |a| bins (pilot predictions, error at 4096 minus 256).** No rise for |a| < 0.3. The rise grows with |a| up to 0.8, but
  the 0.8-0.95 bin rises about 4x less than a^2/(1-a^2) predicts, so that scaling is not supported at high |a|.
  The plateau at h = 256 is roughly flat in |a| below 0.8 (Corollary 8) and 2-3x higher in the top bin.

**Interpretation.** The measurement method is validated. At h = 256, kernel -> N_eff -> sigma^2/N_eff
matches GDN's error to within 13%, though that is a weak test because N_eff is near its ceiling. Its tail rate matches the gates' slow loaded directions within about 2x. Past about 2T the linear-kernel
description no longer predicts the error: the ratio reaches 4.5 in s0, falls below 1 in s1, and is 1.2-1.6 in s2. An account of the rise has to cover this range.

## Overall reading (so far)
- **Part 1 (plateau = EWLS):** confirmed with imposed memory below T; GDN's gates match its plateau only roughly.
- **Part 2 (rise = state growth):** causal in the pilot GDNs (E4), with a predictor for which heads grow (E5).
  It is not yet a quantitative model of the rise's size. It does not explain the early bump.
- **Scope:** pilot-scale 4x128 models with T = 128 on a dev cohort. On Alex's 4x256 fixed-512 checkpoints (E6),
  the clamp does not help, and the pre-registered gate-based plateau prediction fails by 16-26x.
  The 40k reference runs, which do rise strongly, are untested.
