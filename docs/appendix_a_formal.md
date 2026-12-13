# Appendix A (formal): gates, kernels and the long-history error floor

This appendix proves the chain

$$\text{gates} \;\xrightarrow{\ \text{Thm 4}\ }\; \text{per-head kernel} \;\xrightarrow{\ \text{H4}\ }\; \text{model kernel} \;\xrightarrow{\ \text{Def.}\ }\; N_{\text{eff}} \;\xrightarrow{\ \text{Thm 7}\ }\; \text{error} \ge \sigma^2/N_{\text{eff}}.$$

**What is proved and what is assumed.**
- **Proved:** every arrow labelled with a theorem is proved under the hypotheses stated with it.
- **Exact:** Theorem 1 and Lemma 2 need no hypotheses.
- **Assumed:**
  - Hypotheses H1–H5 are idealisations of a trained network. They are not derived.
  - H5 (decoupling of the estimate and the latest value) is needed only for the forecast form, Corollary 8.
  - H1 (independent transitions) and H4 (linear model kernel) are the strongest of them.
  - Section A.6 says which experiment tests each one.

---

## A.0 Setup and notation

**Data.** Given the coefficient $a$, $y_t = a\,y_{t-1} + \varepsilon_t$, with $\varepsilon_t \overset{\text{iid}}{\sim} \mathcal N(0,\sigma^2)$ and $\lvert a\rvert \le 0.95$. Here $\mathcal F_t = \sigma(y_0,\dots,y_t)$, and $\sigma^2$ is the **noise variance**. Every probability and expectation below is conditional on $a$. The stationary second moment is $m_2 := \mathbb E[y^2] = \sigma^2/(1-a^2)$.

**One GDN head.**
- Memory $S_t \in \mathbb R^{d_v\times d_k}$, with $S_0 = 0$.
- Unit keys and queries: $\lVert k_t\rVert = \lVert q_t\rVert = 1$.
- Values $v_t \in \mathbb R^{d_v}$ and gates $\alpha_t, \beta_t \in (0,1)$.

The update is
$$S_t = S_{t-1}P_t + \beta_t v_t k_t^\top, \qquad P_t := \alpha_t\,(I - \beta_t k_t k_t^\top), \qquad o_t = S_t q_t .$$

**Forecast.** $\hat y_{t+1} = \hat a_t\, y_t$. The excess error is $\mathcal E_t := \mathbb E[(\hat y_{t+1} - a y_t)^2] = \mathbb E[(\hat a_t - a)^2 y_t^2]$, measured against the true conditional mean. It is the quantity plotted as "MSE vs oracle".

---

## A.1 Exact structure (no hypotheses)

**Theorem 1 (item decomposition).** For every $t \ge 1$,
$$S_t = \sum_{i=1}^t v_i\, m_{i,t}^\top,\qquad m_{i,i} = \beta_i k_i,\qquad m_{i,t} = P_t\, m_{i,t-1}\ (t > i),$$
and hence $o_t = \sum_{i\le t} v_i\, w_{i,t}$ with readout weight $w_{i,t} := q_t^\top m_{i,t} = q_t^\top P_t P_{t-1}\cdots P_{i+1}\,\beta_i k_i$.

*Proof.* Induction on $t$. For $t=1$, $S_1 = \beta_1 v_1 k_1^\top = v_1 m_{1,1}^\top$. Suppose the formula holds at $t-1$. Then
$$S_t = \sum_{i<t} v_i\, m_{i,t-1}^\top P_t + \beta_t v_t k_t^\top = \sum_{i<t} v_i\,(P_t m_{i,t-1})^\top + v_t m_{t,t}^\top,$$
using $P_t^\top = P_t$. The output identity follows by multiplying by $q_t$. $\square$

**Lemma 2 (one step).** $P_t$ is symmetric. Its eigenvalue is $\alpha_t(1-\beta_t)$ on $\operatorname{span}(k_t)$ and $\alpha_t$ on $k_t^\perp$. For $m \ne 0$, write $c := k_t^\top m/\lVert m\rVert$. Then:

- (a) $\dfrac{m^\top P_t m}{\lVert m\rVert^2} = \alpha_t(1-\beta_t c^2)$;
- (b) $\lVert P_t m\rVert = \alpha_t\sqrt{1-\beta_t(2-\beta_t)c^2}\;\lVert m\rVert$;
- (c) $\beta_i\prod_{j=i+1}^t \alpha_j(1-\beta_j) \le \lVert m_{i,t}\rVert \le \beta_i\prod_{j=i+1}^t\alpha_j$, and therefore $\lvert w_{i,t}\rvert \le \prod_{j=i+1}^t \alpha_j$.

*Proof.* The spectrum follows because $kk^\top$ is the orthogonal projector onto $\operatorname{span}(k)$ when $\lVert k\rVert = 1$.
- (a) $m^\top P m = \alpha(\lVert m\rVert^2 - \beta (k^\top m)^2)$.
- (b) $\lVert P m\rVert^2 = \alpha^2(\lVert m\rVert^2 - 2\beta(k^\top m)^2 + \beta^2 (k^\top m)^2)$.
- (c) Every eigenvalue lies in $[\alpha_j(1-\beta_j),\,\alpha_j]$, and both ends are positive because $\beta_j < 1$. So $\alpha_j(1-\beta_j)\lVert x\rVert \le \lVert P_j x\rVert \le \alpha_j\lVert x\rVert$ for all $x$. Apply this from $j = i+1$ to $t$, starting from $\lVert m_{i,i}\rVert = \beta_i$. The bound on $w$ then follows from Cauchy–Schwarz with $\lVert q_t\rVert = 1$ and $\beta_i < 1$. $\square$

**Corollary 3 (fading alone forces forgetting, pathwise).** If $\alpha_j \le \alpha_{\max} < 1$ for all $j$ almost surely, then $\lvert w_{i,t}\rvert \le \alpha_{\max}^{\,t-i}$ on every sample path. In particular, $\sum_{n\ge0}\sup_t \lvert w_{t-n,t}\rvert \le 1/(1-\alpha_{\max}) < \infty$.

---

## A.2 Gates determine the expected head kernel

**Hypothesis H1 (independent steps).** Given $a$, the per-step gate tuples $X_j = (\alpha_j,\beta_j,k_j,q_j)$ are i.i.d. across $j$.

H1 is an idealisation: real gates are functions of a dependent input. See Remark 2.

Define
$$A := \mathbb E[P_j] = \bar\alpha I - M,\quad \bar\alpha := \mathbb E[\alpha_j],\quad M := \mathbb E[\alpha_j\beta_j k_jk_j^\top],\quad b := \mathbb E[P_j q_j],\quad c := \mathbb E[\beta_j k_j].$$
$A$ and $M$ are symmetric and commute, so they share an orthonormal eigenbasis $\{u_r\}$. Write $M u_r = \mu_r u_r$ and $A u_r = \rho_r u_r$.

**Theorem 4 (expected head kernel).** Under H1, the expected readout weight $w_h(n) := \mathbb E[w_{t-n,t}]$ satisfies:

1. $w_h(0) = \mathbb E[\beta\, q^\top k]$, and for $n\ge1$, **exactly**,
$$w_h(n) = b^\top A^{n-1} c = \sum_r \tilde\gamma_r\,\rho_r^{\,n-1},\qquad \tilde\gamma_r := (b^\top u_r)(c^\top u_r).$$
2. The rates satisfy $1-\rho_r = (1-\bar\alpha) + \mu_r$, with $0 \le \mu_r \le \mathbb E[\alpha\beta] < \bar\alpha$. Hence $0 < \rho_r \le \bar\alpha < 1$.
3. If, in addition, $q_j$ is independent of $(\alpha_j,\beta_j,k_j)$, then $b = A\,\mathbb E[q]$ and $w_h(n) = \sum_r \gamma_r \rho_r^{\,n}$ with $\gamma_r := (\mathbb E[q]^\top u_r)(c^\top u_r)$.
4. $\sum_n \lvert w_h(n)\rvert < \infty$, and the asymptotic decay rate of $w_h$ is $\max\{\rho_r : \tilde\gamma_r \ne 0\}$.

*Proof.*
1. By Theorem 1, $w_{t-n,t} = (q_t^\top P_t)(P_{t-1}\cdots P_{t-n+1})(\beta_{t-n}k_{t-n})$. Each of the three factors is a function of a disjoint set of the $X_j$: index $t$, indices $t-n+1,\dots,t-1$, and index $t-n$. Under H1 these are independent, so the expectation factorises. The middle factor's expectation is $A^{n-1}$ by independence across $j$. Using $P_t^\top = P_t$, $\mathbb E[q_t^\top P_t] = b^\top$. Expand $A^{n-1} = \sum_r \rho_r^{n-1}u_ru_r^\top$.
2. $\rho_r = \bar\alpha - \mu_r$ because $A = \bar\alpha I - M$. Next, $0 \preceq \alpha\beta kk^\top \preceq \alpha\beta I$ pointwise, so $0 \preceq M \preceq \mathbb E[\alpha\beta]\,I$. Finally, $\mathbb E[\alpha\beta] < \mathbb E[\alpha]$ because $\beta < 1$ and $\alpha > 0$.
3. $b = \mathbb E[P q] = \mathbb E[P]\,\mathbb E[q] = A\,\mathbb E[q]$, and $u_r^\top A = \rho_r u_r^\top$.
4. Use the geometric series with $\lvert\rho_r\rvert \le \bar\alpha < 1$. The slowest term with nonzero loading dominates. $\square$

**Remarks.**

1. **Per direction, fading and overwriting add.** Fading contributes $1-\bar\alpha$ in every direction. Overwriting contributes $\mu_r$, which is large along frequently written key directions and near 0 along directions the keys rarely hit. The tail of the kernel is set by the slowest *loaded* direction, which is about $1-\bar\alpha$ if any loaded direction is rarely overwritten.
   - A single scalar $\alpha(1-\beta c^2)$, with $c$ measured on consecutive keys, measures the *fast* directions. It is not an estimate of the tail.
2. **Beyond H1 (not proved here).** Under weak dependence ($\phi$-mixing gate tuples with summable coefficients), $\mathbb E[P_t\cdots P_{i+1}]$ differs from $A^n$ by a correction controlled by the mixing coefficients and by how far each $P_j$ is from $\bar\alpha I$. A single path decays at the top Lyapunov exponent of the product (Furstenberg–Kesten 1960; Oseledets 1968). For near-identity transitions, that exponent agrees with $\log\max\rho_r$ to first order (Kushner–Yin 2003).
   - Theorem 4 is therefore exact for the idealised model and a *prediction* for the trained one. Corollary 3, by contrast, holds pathwise with no hypotheses.

---

## A.3 From the per-head kernel to the model kernel (hypotheses)

The forecast depends on all heads and layers. Formally:

**Hypothesis H2 (stationary linear kernel; Approximation 2 of the draft).** There are:
- deterministic weights $w(0), w(1), \dots$, not depending on $t$;
- an estimating function $\psi_j = \psi(y_{j-1}, y_j; a)$;
- deterministic biases $b_t$;
- remainders $r_t$ with $\mathbb E[r_t^2] = o(1/N_{\text{eff}}(t))$;

such that
$$\hat a_t - a = \frac{\sum_{n=0}^{t-1} w(n)\,\psi_{t-n}}{W_t\, J} + b_t + r_t,\qquad W_t := \sum_{n<t} w(n) \ne 0,\quad J := \mathbb E[-\partial_a\psi_j] \ne 0 .$$

**Hypothesis H3 (regularity of $\psi$).**
- $\mathbb E[\psi_j \mid \mathcal F_{j-1}] = 0$ for every $a$ in a neighbourhood of the truth.
- $\psi$ is differentiable in $a$, with $\mathbb E[\psi_j^2] < \infty$.
- Differentiation and conditional expectation can be interchanged.
- $y$ is stationary, i.e. $y_0$ is drawn from the stationary law. See Remark 5 for the $y_0 = 0$ start used in the experiments.

**Hypothesis H4 (composition).** The model kernel is a finite sum of per-head kernels, convolved across layers:
$$w = \sum_{\text{paths}} \kappa_{\text{path}}\; w_{h_1} * w_{h_2} * \cdots,$$
with path weights $\kappa \in \mathbb R$ that do not depend on $t$. H4 is what "linearising the network" means. It is the least justified link, and A.4 route 2 bypasses it by measuring $w$ directly.

**Proposition 5 (summability survives composition).** If every per-head kernel is absolutely summable, so is any $w$ of the H4 form. In particular, under the hypotheses of Theorem 4 or of Corollary 3, the model kernel is summable.

*Proof.* Absolutely summable sequences are closed under finite sums. They are also closed under convolution, since $\lVert f*g\rVert_{1} \le \lVert f\rVert_{1}\lVert g\rVert_{1}$ (Young's inequality on $\mathbb Z$). $\square$

---

## A.4 Kernel to error floor

**Definition (Kish effective sample size).**
$$N_{\text{eff}}(t) := \frac{\big(\sum_{n<t} w(n)\big)^2}{\sum_{n<t} w(n)^2}.$$

**Lemma 6 (Godambe bound for one step).** Under H3,
$$\frac{J^2}{\mathbb E[\psi^2]} \le I := \mathbb E[s^2] = \frac{m_2}{\sigma^2},\qquad s := \partial_a \log p_a(y_j\mid y_{j-1}) = \frac{y_{j-1}(y_j - a y_{j-1})}{\sigma^2},$$
with equality if and only if $\psi = \kappa\, s$ almost surely for a constant $\kappa$.

*Proof.* Differentiate the identity $\int \psi(y_{j-1}, y; a)\,p_a(y\mid y_{j-1})\,dy = 0$ in $a$ (allowed by H3):
$$\mathbb E[\partial_a\psi \mid y_{j-1}] + \mathbb E[\psi\, s\mid y_{j-1}] = 0.$$
Taking expectations gives $J = \mathbb E[\psi s]$. Cauchy–Schwarz gives $J^2 \le \mathbb E[\psi^2]\,\mathbb E[s^2]$, with equality if and only if $\psi$ and $s$ are proportional. Finally, $\mathbb E[s^2] = \mathbb E[y_{j-1}^2\,\varepsilon_j^2]/\sigma^4 = m_2/\sigma^2$, because $\varepsilon_j$ is independent of $y_{j-1}$. $\square$

**Theorem 7 (error floor).** Assume H2 and H3.

1. **Parameter error, exact up to the remainder.**
$$\mathbb E[(\hat a_t - a)^2] \;\ge\; \frac{\sigma^2}{m_2\,N_{\text{eff}}(t)}\,(1+o(1)) + b_t^2 .$$
Equality (up to $o(1)$) holds if and only if $\psi \propto s$ and $b_t = 0$, i.e. when $\hat a_t$ is, to first order, the $w$-weighted least-squares estimate.
2. **The kernel cannot beat Bayes.** $N_{\text{eff}}(t) \le t$, with equality if and only if $w(0) = \dots = w(t-1)$.
3. **Summable kernels plateau.** If $\sum_n\lvert w(n)\rvert < \infty$ and $w(n_0) \ne 0$, then for all $t > n_0$,
$$N_{\text{eff}}(t) \le \frac{\big(\sum_n \lvert w(n)\rvert\big)^2}{w(n_0)^2} =: N^\star < \infty,$$
so $\mathbb E[(\hat a_t - a)^2] \ge \sigma^2/(m_2 N^\star)\,(1+o(1))$ does not go to 0. By contrast, the Bayes / OLS error is $\sigma^2/(m_2 t)\,(1+o(1)) \to 0$ (Mann & Wald 1943).
4. **Scale invariance.** $N_{\text{eff}}$ is unchanged by $w \mapsto c\,w$ for $c \ne 0$, so output normalisation and gating scale factors do not enter.

*Proof.*
1. Let $L_t := \sum_{n<t} w(n)\psi_{t-n}/(W_tJ)$. By H3, $(\psi_j)$ is a martingale-difference sequence for $(\mathcal F_j)$. So $\mathbb E[L_t] = 0$ and, for $j<k$, $\mathbb E[\psi_j\psi_k] = \mathbb E[\psi_j\,\mathbb E[\psi_k\mid\mathcal F_{k-1}]] = 0$. By stationarity, $\mathbb E[\psi_j^2] = \mathbb E[\psi^2]$ for every $j$. Hence, exactly,
$$\mathbb E[L_t^2] = \frac{\sum_{n<t} w(n)^2\,\mathbb E[\psi^2]}{W_t^2 J^2} = \frac{1}{N_{\text{eff}}(t)}\cdot\frac{\mathbb E[\psi^2]}{J^2} \;\ge\; \frac{1}{N_{\text{eff}}(t)\, I} = \frac{\sigma^2}{m_2 N_{\text{eff}}(t)},$$
by Lemma 6. Since $b_t$ is deterministic and $\mathbb E[L_t] = 0$, $\mathbb E[(L_t + b_t)^2] = \mathbb E[L_t^2] + b_t^2$. The remainder changes this by at most a factor $1+o(1)$, by Cauchy–Schwarz and $\mathbb E[r_t^2] = o(1/N_{\text{eff}})$. The equality case is the equality case of Lemma 6, together with $b_t = 0$.
2. Cauchy–Schwarz in $\mathbb R^t$: $\big(\sum_{n<t} w(n)\cdot 1\big)^2 \le t\sum_{n<t} w(n)^2$, with equality if and only if $w$ is constant on $\{0,\dots,t-1\}$.
3. The numerator is at most $(\sum\lvert w\rvert)^2$, and the denominator is at least $w(n_0)^2$. Then apply part 1.
4. Immediate. $\square$

**Corollary 8 (forecast error).** Assume, in addition:

**Hypothesis H5 (decoupling).** $\mathbb E[(\hat a_t - a)^2 y_t^2] = m_2\,\mathbb E[(\hat a_t - a)^2]\,(1+o(1))$ as $N_{\text{eff}}(t)\to\infty$.

Then
$$\mathcal E_t \;\ge\; \frac{\sigma^2}{N_{\text{eff}}(t)}\,(1+o(1)) + m_2 b_t^2 ,$$
which does **not** depend on $a$ when $b_t = 0$. For a geometric kernel $w(n) = \lambda^n$,
$$N_{\text{eff}}(t) = \frac{1+\lambda}{1-\lambda}\cdot\frac{1-\lambda^t}{1+\lambda^t}\ \nearrow\ \frac{1+\lambda}{1-\lambda},\qquad \mathcal E_\infty \ge \frac{\sigma^2(1-\lambda)}{1+\lambda}(1+o(1)),$$
the steady-state result for recursive least squares with forgetting (Ljung & Söderström 1983). For the mixture kernel of Theorem 4(3),
$$\sum_{n\ge0} w = \sum_r\frac{\gamma_r}{1-\rho_r},\qquad \sum_{n\ge0} w^2 = \sum_{r,s}\frac{\gamma_r\gamma_s}{1-\rho_r\rho_s}.$$

*Proof.* Multiply Theorem 7(1) by $m_2$ and use H5.
- **Geometric kernel:** $\sum_{n<t}\lambda^n = \dfrac{1-\lambda^t}{1-\lambda}$ and $\sum_{n<t}\lambda^{2n} = \dfrac{1-\lambda^{2t}}{1-\lambda^2}$. Their ratio simplifies using $1-\lambda^{2t} = (1-\lambda^t)(1+\lambda^t)$ and $1-\lambda^2 = (1-\lambda)(1+\lambda)$.
- **Mixture kernel:** sum the geometric series term by term, using $0 < \rho_r < 1$ from Theorem 4(2). $\square$

**Remarks.**

3. **Why H5 is reasonable.** $y_t$ is a function of the last $O(1/(1-\lvert a\rvert))$ innovations, which carry an $O(1/N_{\text{eff}})$ share of the kernel's weight when $w$ is spread out. A martingale CLT for $\sqrt{N_{\text{eff}}}\,L_t$ with asymptotically negligible weights then gives asymptotic independence. We assume H5 rather than prove it.
4. **Shrinkage can undercut the bound at small $N_{\text{eff}}$.** Theorem 7 covers estimators that are linear in $\psi$ with a *deterministic* bias. Data-dependent shrinkage toward the prior falls outside H2, and its advantage is $O(1)$ relative to $1/N_{\text{eff}}$ only when $N_{\text{eff}}$ is small.
   - This is observed: the memory-8 fixed-$\lambda$ model sits about 20% below EWLS-Bayes.
5. **The $y_0 = 0$ start.** With $y_0 = 0$, $\mathbb E[y_j^2] = m_2(1-a^{2j})$, so $\mathbb E[\psi_j^2]$ and $J_j$ converge geometrically fast. The proof of Theorem 7(1) goes through with $w(n)$ replaced by $w(n)\sqrt{\mathbb E\psi_{t-n}^2}$ in the denominator and $w(n)J_{t-n}$ in the numerator. The two versions agree up to $O(\sum_{n} \lvert w(t-n)\rvert\, a^{2n}/W_t)$, which vanishes for $t \gg 1/(1-a^2)$.

---

## A.5 Summary of the logical chain

| Link | Statement | Status |
|---|---|---|
| Memory structure | Theorem 1, Lemma 2 | exact |
| Fading implies a summable kernel (pathwise) | Corollary 3 | exact if $\alpha \le \alpha_{\max} < 1$ |
| Gates give the expected head kernel | Theorem 4 | exact under H1; prediction otherwise |
| Head kernels give the model kernel | Proposition 5 (summability) under H4 | H4 assumed |
| Kernel gives $N_{\text{eff}}$ | definition | — |
| $N_{\text{eff}}$ gives the floor | Theorem 7, Corollary 8 | exact under H2, H3 (+ H5 for the forecast form) |

Combining Corollary 3, Proposition 5 and Theorem 7(3): **if every head's fading gate is bounded away from 1 and H2–H5 hold, the excess forecast error has a positive floor, while Bayes goes to 0.**

The *level* of the floor needs the model kernel $w$. Theorem 4 predicts it from the gates only together with H1 and H4.

## A.6 What each experiment tests

| Hypothesis or claim | Test | Result so far |
|---|---|---|
| Theorem 7 / Corollary 8 with a *known* geometric kernel | E1: fixed-$\lambda$ models vs EWLS (`results/2026-12-07-ewls-calibration`) | Holds within about 5% at memory 32. Below the bound at memory 8 (Remark 4). 2–5x above it once memory $\ge T$ (inefficient readout past the training length) |
| Route-2 measurement itself | Jacobian kernel on fixed-$\lambda$ models | recovers the true kernel closely (Kish $N_{\text{eff}}$ within about 6%, tail rates within 0.0001) |
| H2 (stationary linear kernel) | Route 2 on pilot GDNs at several $j$ | not established. Past about $2T$, $N_{\text{eff}}$ changes non-monotonically with $j$, and the oldest weights turn negative in 2 of 3 seeds; nonstationarity is not separated from projection error |
| Corollary 8 level | Route 3: measured error vs $\sigma^2/N_{\text{eff}}$ from the Jacobian kernel | within 13% at $h = 256$ in all 3 pilot seeds, a weak test because $N_{\text{eff}}$ (178–231) is near its ceiling of 256; 22–30% below at $h = 128$; inconsistent past 512 |
| Theorem 4 vs reality (H1) | Route 1: slow loaded eigenvalues of $A$ vs the Jacobian tail rate | tail memory 140–258 vs 162–326 from the slow loaded directions (within about 2x); the largest eigenvalues (1,000–5,000) and the scalar shortcut (< 93) do not match |
| $a$-independence of the floor (Corollary 8, $b_t = 0$) | Plateau binned by $\lvert a\rvert$ (pilot) | roughly flat for $\lvert a\rvert < 0.8$; 2–3x higher for $0.8$–$0.95$ |
| Scalar shortcut $\alpha(1-\beta c^2)$, consecutive-key $c$ | Pre-registered prediction on the 4x256 checkpoints | failed (16–26x). It measures fast directions, not the tail (Remark 1) |

## References
Furstenberg & Kesten (1960); Godambe (1960); Heyde (1997); Kish (1965); Kushner & Yin (2003); Ljung & Söderström (1983);
Mann & Wald (1943); Oseledets (1968); van der Vaart (1998); Yang et al. (2024); Yang, Kautz & Hatamizadeh (2025).
