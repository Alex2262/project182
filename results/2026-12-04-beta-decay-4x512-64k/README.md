# December 4: beta decay at 4×512, evaluated to 64k (partial)

This partial pilot ran on a laptop (`device: mps`). The planned grid was arms `base`, `rls` and `learned2` × seeds 0, 1 and 2. Only **seed 0** finished.

- **Model:** 4×512 GDN (4 heads, key dim 128, chunk 64).
- **Training:** 2500 steps, batch 16, train length 128, learning rate 1e-3.
- **Evaluation:** `ar1_comparison_v1`, 2048 series, histories 512 to 65,536.

MSE vs the oracle:

| arm | 512 | 2k | 8k | 16k | 65k |
|---|---|---|---|---|---|
| base | 3.41e-3 | 1.58e-2 | 2.74e-2 | 3.13e-2 | 3.47e-2 |
| rls | 1.39e-3 | 1.42e-3 | 1.49e-3 | 1.64e-3 | 1.85e-3 |
| learned2 | 1.60e-3 | 1.87e-3 | 2.02e-3 | 2.02e-3 | 1.54e-3 |
| Bayes | 4.81e-4 | 1.35e-4 | 2.63e-5 | 1.33e-5 | 3.81e-6 |

This base gets worse as history grows, unlike the 4×256 models trained on 512-step histories. Treat this as a single-seed pilot. The full-scale study is in [2026-12-07-decay-ablations-full-scale](../2026-12-07-decay-ablations-full-scale/README.md).

**Files:** `results.json` holds the config, per-run MSE, gates and p trajectories. `*_pred.npy` are the predictions. The checkpoints (`*.pt`) are not committed.
