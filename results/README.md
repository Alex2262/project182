# Experiment results

The [submitted-paper guide](../reproduce/submitted/README.md) maps each published figure and table to its source data and weights.

- **[December 12: schedule packet tests on the original checkpoints](2026-12-12-packets-berkeley-checkpoints/README.md)**: all conditions on seeds 185/186/188, including the trained-coupled seed 188 missing from the [replication](2026-12-12-final-schedule-packets/README.md). Schedules partly repair the packet failures: trained coupling cuts arrival gain from 10.2 to 2.9 (Bayes 1) and raises the gain 8k later from 0.01 to 0.83 (Bayes 1).

- **[December 7: EWLS calibration and state-norm clamp](2026-12-07-ewls-calibration/README.md)**: tests the two-part explanation of GDN test-time error. Small fixed-memory models reach the EWLS error when memory is below the training length. Holding each head's state norm fixed past T removes the late rise in the pilot 4x128 GDNs (27-51% lower error at 4096), while the same clamp hurts a fixed-memory control. Which heads grow is predicted by 1/(1-alpha) (Spearman 0.90). On Alex's 4x256 fixed-512 checkpoints neither result carries over: they barely rise, the clamp raises error by about 2-26% past 512, and the pre-registered gate-based plateau prediction is 16-26x too high.

- **[December 7: full-scale decay ablations (test-time grid, train-time arms, diagnostics)](2026-12-07-decay-ablations-full-scale/README.md)**: These ran on Alex's 4×256 GDN checkpoints (seeds 185/186/188) and `ar1_comparison_v1`. Decaying β and α *together* gives the gains: about 0.78× MSE at 65k as a test-time patch, and about 0.23× when trained in (`coupled_train`). Decaying β alone or α alone hurts. A pre-registered confirmation cohort reproduces these results, and a regime-shift test shows the expected slower tracking. There is also a [partial 4×512 laptop pilot](2026-12-04-beta-decay-4x512-64k/README.md).

- **[December 2–3: shrinking GDN write strength over time (local beta-decay pilot)](2026-12-02-local-beta-decay-pilot/README.md)**: a 4×128 GDN trained on 128- and 512-step histories, with a built-in `beta_t ~ t^-p` schedule. This covers nine arms × 3 seeds, including the [p-init and training-length follow-up](2026-12-03-p-init-and-training/README.md). Small p (about 0.1) or `alpha = 1` with 1/t writes (`rls`) keeps improving to about 16× the training length. Training barely moves p. There is a [plain-language summary](2026-12-02-local-beta-decay-pilot/SUMMARY.md). Laptop runs on a dev cohort, not `ar1_comparison_v1`.

- **[November 30: fixed-cohort baseline and history-gradient comparison](2026-11-30-fixed-cohort-comparison/README.md)** — all curves use the same 2,048 series at nested prefixes from 512 to 64k; aggregate and per-seed plots, predictions, and verified cohort hashes.

- **[V1 figures and CPU reproduction](../report/v1/README.md)** — the four manuscript figures with a single script that rebuilds them from committed predictions and logs.

- **[November 24: long-context adaptation versus matched reset training](2026-11-24-long-context-adaptation/README.md)** — ten completed jobs, fresh 80k baselines, two paired adaptation seeds, layer resets, verified cloud completion, and report-ready PDF plots.
- **[November 24: 4×256 reference models, 40k steps](2026-11-24-reference4x256-40k/FINDINGS.md)** — 12 completed runs, warmup/cosine schedules, full versus latest-2k histories through 64k, and 36 checkpoint evaluations.
- **[November 24: 6×256 reference models, 20k steps](2026-11-24-reference6x256/FINDINGS.md)** — eight runs, constant-LR controls and seed-dependent long-history behavior.
- **[November 24: learning curves across earlier model sizes](2026-11-24-learning-curves/README.md)** — comparable fixed-history validation and training curves; different architectures and schedules prevent a depth-only interpretation.
- **[November 24: legacy 64k evaluation](2026-11-24-forecast-64k/README.md)** — extended Transformer and GDN results.
- **[November 24: carried-state training](2026-11-24-forecast-warmup/README.md)** — carry-versus-reset training intervention.

- **[November 24: paired full-history versus recent-window forecasts](2026-11-24-forecast-windows/)** — three frozen models on the same targets: full history wins at 4k, but latest-2,048 replay wins at 16k; local CPU evaluation, paired uncertainty, and reproducible artifacts.

- **[November 23: 30k optimization continuations](2026-11-23-forecast-optimization/)** — three paired seeds, constant versus cosine learning rate; large accuracy gains from decay, with long-history deterioration remaining.

- **[November 23: training-history sweep through 16k observations](2026-11-23-forecast-horizon/)** — nine new GDN runs, matched reset control, six extended baseline evaluations, and predeclared deterioration points.

- **[November 23: streaming AR(1), 10k updates × three seeds](2026-11-23-forecast-ar1-10k/)** — all twelve runs complete; training-length intervention, seed variability, checkpoint trajectories, and verified retained weights.

- **[November 23: streaming AR(1) forecasting](2026-11-23-forecast-ar1/)** — GDN and Transformer, short versus mixed training lengths; four completed 2,000-update runs, first history-length curves, and convergence checks. One training seed; exploratory validation.
- **[November 23: forecasting preparation](2026-11-23-forecast-preparation/)** — statistical reference feasibility and CPU verification before the learned-model pilot.
- **[November 20: noisy linear regression, four architectures × three seeds](2026-11-20-linear-d5/)** — 2k/5k/10k checkpoint comparison, confirmation errors, learning curves, order sensitivity, and decay gates.

Each report includes viewable figures and downloadable CSV/JSON tables. Training and evaluation code lives in the repository root. The forecasting reports include compact predictions and references for reproducing their plots and tables. Raw model checkpoints are excluded from Git; their locations are documented in the manifests.
