# Hypothesis H1 & H2 Report: Coupled State-Norm Equilibrium Annealing and the Stability–Plasticity Trade-off in Gated DeltaNet

## Executive Summary
On locally trained 2-layer, width-64, 4-head pure-PyTorch Gated DeltaNet (`Forecaster`, `src/forecast_models.py`, 3 seeds: `185, 186, 188`, trained on 128-step AR(1) histories):
1. **H1 Confirmed (Coupled Equilibrium Annealing):** Jointly scaling **both** write strength $\beta_t' = \gamma(t)\beta_t$ and log-decay $\log\alpha_t' = \gamma(t)\log\alpha_t$ with $\gamma(t) = \min(1, T_0/t)^p$ (`T0=64, p=1.0, all_heads`, locked on dev) cuts untouched confirmation oracle MSE at $t=2048$ (256 series, seed `991205`) by **57.9%** (`0.002102` $\to$ `0.000885`), improving **every single seed** (including seed `186` which had zero slow heads!). In contrast, `beta_only` (`0.006593`, +213.7% worse) suffers **state starvation** ($\|S_t\|_F$ collapses from `0.936` to `0.558`), and `beta_alpha1` (`0.008205`, +290.3% worse) suffers **OOD state-norm drift** ($\|S_t\|_F$ grows to `1.423`).
2. **H2a Confirmed (Recency Rebalancing):** On Bayes-aligned input perturbations ($t=1024$), `coupled_eq` reduces GDN's excessive recent-band gain (`3.48` $\to$ `0.73`) and boosts its neglected oldest-band gain (`0.076` $\to$ `1.90`), moving both toward the Bayes reference (`1.0`).
3. **H2b Confirmed (Stability–Plasticity Trade-off):** When the AR(1) coefficient abruptly switches mid-stream ($a_1 \to a_2$ at $t=1024$), `coupled_eq` is **35.7× slower to adapt** by $t=2048$ (`0.0926` vs `baseline` `0.00259`), proving that $1/t$ annealing trades away non-stationary plasticity for stationary evidence accumulation.

---

## 1. Hypotheses & Connection to Team Story

### Hypothesis 1 (H1): Coupled State-Norm Equilibrium Annealing
- **Team Context:** Avy's 4×128 pilot showed that shrinking $\beta_t' = \min(1, T_0/t)\beta_t$ on slow heads cut error by 61–66%, **but** (1) starting early ($T_0=64$) caused MSE to bend back up at long horizons, (2) turning off fading ($\alpha_t'=1$) made frozen models worse, and (3) applying $\beta$-decay to `all_heads` exploded error (`2.36e-2` vs `4.19e-4` on 4×256). Prarthan's local pilot likewise found that training with $1/t$ $\beta$-decay while leaving $\alpha<1$ enabled made error **4.2–7.7× worse**.
- **Mechanism:** In a linear recurrence, steady-state memory magnitude scales as $\|S_{\text{eq}}\|_F \propto \beta / (1 - \alpha)$. Shrinking $\beta$ alone drains the state once $t$ exceeds the fading half-life (**state starvation**), while setting $\alpha=1$ alone breaks the equilibrium norm relative to frozen readouts (**OOD norm drift**).
- **Proposed Zero-Retraining Rule:**
  $$\gamma(t) = \min\!\left(1, \frac{T_0}{t}\right)^p, \qquad \beta_t' = \gamma(t)\beta_t, \qquad \log\alpha_t' = \gamma(t)\log\alpha_t \;\;(\alpha_t' = \alpha_t^{\gamma(t)})$$
  This keeps $\beta_t'/(1-\alpha_t')$ invariant while stretching memory half-life as $O(t)$.

### Hypothesis 2 (H2): Recency Rebalancing & Stability–Plasticity Trade-off
- **H2a (Walkthrough Section 09 Connection):** If GDN's plateau stems from excessive recency weighting (`Latest-512` gain $\gg 1$, `Oldest-band` gain $\ll 1$), `coupled_eq` should move both band gains toward `1.0` without retraining.
- **H2b (Avy's Dynamic-Regime Question):** Because $1/t$ annealing suppresses new writes at large $t$, it assumes stationarity. Under an abrupt regime shift ($a_1 \to a_2$ at $t=1024$), `coupled_eq` should adapt much more slowly than unmodified `baseline`.

---

## 2. Experimental Setup (Local CPU, No Modal)
- **Model:** 2-layer, width-64, 4-head (`key_dim=16, chunk_size=64`) pure-PyTorch GDN (`Forecaster`, `src/forecast_models.py`, matching `src/conf/forecast_pilot.yaml`) + 2×64 `transformer_nope` control.
- **Training:** 800 Adam steps, batch size 32, sequence length 128, peak LR `1e-3` with 10% linear warmup + cosine decay, AR(1) $a \sim U[-0.95, 0.95]$, $\epsilon_t \sim \mathcal{N}(0, 0.5^2)$, $y_0=0$. Final training losses: GDN `s185=0.2625`, `s186=0.2572`, `s188=0.2559`; Transformer `s185=0.2633` (noise floor `0.25`).
- **Disjoint Splits:**
  - Head classification & Phase 1A norm audit: `seed=93091003` (32 series, threshold half-life `> 256` steps). Selected slow heads: `s185: [[], [2]]`, `s186: [[], []]`, `s188: [[], [0]]`.
  - Dev sweep: `seed=777` (128 series, histories `64..2048`).
  - Untouched confirmation: `seed=991205` (256 series, evaluated **once** with dev-locked config).

---

## 3. Results

### 3.1 Phase 1A: State-Norm Mechanism Audit (`seed=93091003`, 32 series, `T0=128, p=1.0, slow_heads`)
| History | `baseline` $\|S_t\|_F$ | `beta_only` $\|S_t\|_F$ | `beta_alpha1` $\|S_t\|_F$ | `coupled_eq` $\|S_t\|_F$ |
|---:|---:|---:|---:|---:|
| 64 | 0.648 | 0.648 | 0.648 | 0.648 |
| 256 | 1.024 | 0.936 | 1.046 | 0.972 |
| 512 | 1.193 | 0.899 | 1.200 | 1.061 |
| 1024 | 1.303 | 0.749 | 1.323 | 1.125 |
| 2048 | 1.340 | **0.558** (starvation) | **1.423** (drift) | **1.172** (stable) |

- **Falsification Check:** `beta_only` loses 58% of its slow-head state norm by $t=2048$ (and readout norm $\|S_t q_t\|_2$ drops from `0.502` at $t=256$ to `0.244` at $t=2048$). `beta_alpha1` drifts upward (`1.423`, readout `0.724`). `coupled_eq` preserves a bounded, smooth equilibrium (`1.172`, readout `0.604`).

![Mechanism Norms](plot2_mechanism_norms.png)

### 3.2 Phase 1B: Dev Sweep & Untouched Confirmation (`seed=991205`, 256 series)
On the dev sweep (`seed=777`), `coupled_eq` with `T0=64, p=1.0, all_heads` achieved the lowest 2,048-step MSE (`0.000912` vs `baseline` `0.002251`), completely eliminating both the early-$T_0$ bend-up and the `all_heads` collapse.

Evaluating this locked configuration **once** on untouched confirmation (`seed=991205`, 256 series):

| History | `Bayes` | `baseline` | `beta_only` (`T0=64, all`) | `beta_alpha1` (`T0=64, all`) | `coupled_eq` (`T0=64, all`) | H1 vs `baseline` | H1 / `Bayes` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.005154 | 0.006507 | 0.006507 | 0.006507 | 0.006507 | 0.0% | 1.26× |
| 128 | 0.002083 | 0.002620 | 0.002389 | 0.005282 | 0.002417 | -7.7% | 1.16× |
| 256 | 0.000808 | 0.001853 | 0.001922 | 0.004646 | **0.001499** | -19.1% | 1.86× |
| 512 | 0.000604 | 0.002266 | 0.002310 | 0.005877 | **0.001136** | -49.9% | 1.88× |
| 1024 | 0.000204 | 0.002905 | 0.004233 | 0.007186 | **0.001684** | -42.0% | 8.25× |
| 2048 | 0.000124 | 0.002102 | 0.006593 | 0.008205 | **0.000885** | **-57.9%** | 7.13× |

Per-seed confirmation MSE at $t=2048$:
- **Seed 185:** `0.002218` $\to$ `0.000802` (**-63.8%**)
- **Seed 186** (0 slow heads selected): `0.002401` $\to$ `0.000776` (**-67.7%**)
- **Seed 188:** `0.001686` $\to$ `0.001077` (**-36.1%**)

![Main Curve](plot1_main_curve.png)
![Ablation](plot3_ablation.png)

### 3.3 H2a & H2b: Perturbation Gain & Regime-Shift Plasticity
- **H2a (Bayes-Aligned Perturbation Gain at $t=1024$, 64 series, $\epsilon=0.015$):**
  - Recent band (`1–256` steps ago): `baseline` = `3.481` $\to$ `coupled_eq` = **`0.732`** (target `1.0`).
  - Oldest band (`768–1023` steps ago): `baseline` = `0.076` $\to$ `coupled_eq` = **`1.898`** (25× stronger old-evidence response).
- **H2b (Regime Shift $a_1 \to a_2$ at $t=1024$, 128 series):**
  - Pre-shift ($t=512$): `coupled_eq` (`0.000775`) beats `baseline` (`0.001925`).
  - Post-shift ($t=2048$): `baseline` (`0.002591`) adapts **35.7× better** than `coupled_eq` (`0.092638`).

![H2 Perturbation and Regime Shift](plot4_h2_perturbation_and_regime.png)

---

## 4. What These Results Mean
1. **Why `beta_only` bent up & why `all_heads` failed before:** Uncoupled $\beta$-decay starves fast-fading heads (and even slow heads past their half-life). Coupled equilibrium annealing (`coupled_eq`) preserves $\beta/(1-\alpha)$, making it safe and beneficial across **all heads** and **early turn-ons** ($T_0=64$), even on seeds with zero naturally slow heads.
2. **Fundamental Trade-off:** Static $1/t$ coupled annealing solves stationary long-context AR(1) evidence aggregation without retraining, but sacrifices plasticity under non-stationary regime shifts—motivating future work on *surprise-gated* (error-triggered) resets combined with coupled equilibrium annealing.

---

## 5. Reproducibility
- **Git commit:** `bc80e6a6db2537dbd27cb470ef46c2074b5ea338`
- **Environment:** Python `3.12.7`, PyTorch `2.9.1` (CPU, Apple M3 Pro)
- **Commands:**
  ```bash
  python3 scripts/exp_h1_coupled_eq/run_local_h1_h2.py --steps 800
  python3 scripts/exp_h1_coupled_eq/plot_h1.py --results-dir results/2026-12-h1-coupled-eq
  ```
