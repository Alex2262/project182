# H1: Coupled State-Norm Equilibrium Annealing & H2: Stability–Plasticity Trade-off

This document summarizes the standalone H1/H2 experiments added without modifying any existing `src/` or `results/` files.

## Overview
- **Code & Runner:** [`scripts/exp_h1_coupled_eq/`](../scripts/exp_h1_coupled_eq/)
  - `forecast_models_h1.py`: Copy of `src/forecast_models.py` with optional `gate_hook` and `norm_logger` instrumentation.
  - `h1_coupled_eq.py`: Coupled $(\alpha_t', \beta_t')$ annealing schedule $\gamma(t) = \min(1, T_0/t)^p$ and state-norm logging.
  - `run_local_h1_h2.py`: End-to-end local CPU experiment runner (3 GDN seeds + Transformer control, Phase 1A norm audit, Phase 1B dev sweep + untouched confirmation, H2a perturbation gain, H2b regime-shift test).
  - `plot_h1.py`: Generates Plots 1–4 from saved CSVs.
  - `modal_h1.py`: Optional Modal A100-80GB launcher for canonical 4×256 checkpoints.
- **Tests:** [`tests/test_h1_coupled_eq.py`](../tests/test_h1_coupled_eq.py)
- **Results & Full Report:** [`results/2026-12-h1-coupled-eq/REPORT.md`](../results/2026-12-h1-coupled-eq/REPORT.md)

## Quick Reproduction
```bash
pytest tests/test_h1_coupled_eq.py -v
python3 scripts/exp_h1_coupled_eq/run_local_h1_h2.py --steps 800
python3 scripts/exp_h1_coupled_eq/plot_h1.py --results-dir results/2026-12-h1-coupled-eq
```
