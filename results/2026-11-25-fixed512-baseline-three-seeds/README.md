# Frozen fixed-512 baseline, three seeds

This is the current baseline selected by Alexander on November 25, 2026. Earlier alternating-length recipes and learning-rate sweeps are historical comparisons.

Both architectures use four layers, width 256, four heads, MLP width 768, fixed training history 512, effective batch 256 (four microbatches of 64), and 2,500 optimizer steps. Each run consumes 327,680,000 prediction positions. Peak LR is 1e-4, with linear warmup over 8,192,000 positions, starting at 0.1 times peak, followed by cosine decay to 1e-5. Adam uses (0.9, 0.999), epsilon 1e-8, no weight decay, and gradient clipping at 1. The existing reference implementations and AR(1) distribution are unchanged.

Seeds 185, 186, and 187 are included for both architectures. Training-stream hashes agree across architectures for each seed. The Transformer is evaluated through 16k; GDN is evaluated through 64k. Full-history and latest-512 replay use identical queries on the existing 512-series development cohort. This is not an untouched confirmation set.

The GDN extensions load the exact final checkpoints, verify their SHA256 hashes, and reproduce all 512-context predictions exactly. No additional training is performed for extension. Each model still receives only 512-token training sequences.

![History comparison](history.png)

At 16k, mean full-history oracle-mean MSE is 5.88e-5 for Transformer and 3.91e-4 for GDN. GDN remains near 3.9e-4 through 64k; latest-512 replay is worse in all three GDN seeds at 16k, 32k, and 64k. These results establish a plateau under this recipe, rather than reproducing the sharp long-history degradation of the older training setup. They do not identify the mechanism responsible for the plateau or isolate which training change explains the difference from older results.

`metrics.csv` contains per-seed final-checkpoint metrics. `summary.json` contains grouped results and source paths. `raw/` contains predictions, Bayesian references, configurations, training logs where applicable, and source snapshots. Checkpoints remain on the personal Modal volume. `resolved_plan.json` records the three new training runs and three evaluation-only jobs; the source map in `summary.json` also records the three reused training runs.

Regenerate from the local downloaded artifacts with:

```sh
uv run --no-project --with numpy==2.2.6 --with matplotlib python scripts/summarize_forecast_fixed512_baseline.py --batch alex_261125_fixed512_seeds_181642
```

The plot shows means and full seed ranges, not confidence intervals. All runs used personal Modal infrastructure; no MatX compute was used.
