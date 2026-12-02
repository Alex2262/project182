# Selective beta schedules

Five inference conditions on existing fixed-512, 4×256 GDN checkpoints, seeds 185/186/188. No training. Each seed selects heads solely from 32 separately generated calibration series (seed 93091003), using median alpha-only norm half-life greater than 1,024 steps. We trace writes at 1,024/2,048/3,072 through 8,192 and treat uncrossed half-lives as lower bounds. Selection is frozen before forecast evaluation.

Conditions are original; selected heads with min(1,512/t); selected heads with min(1,1024/t); all heads with min(1,512/t); and selected heads with a fixed half multiplier after 512. Multipliers act on sigmoid(beta logits), affecting both correction of old memory and addition of new writes. Positions count globally within the series across evaluation chunks; they reset only for a fresh series batch. Alpha parameters and all model weights are unchanged.

All forecasts use the canonical 2,048-series validation cohort, seed 93090003, at identical nested prefixes through 64k. Reference-array hashes and full input-stream hash are verified. Neutral hooks reproduce untouched predictions exactly; all modified conditions match original predictions before their turn-on point. Model parameter hashes remain unchanged. Prior baseline reproduction differences are reported in summary.json.

The Transformer reference reuses canonical predictions from seeds 185/186/187. This differs from the GDN seed set and is shown explicitly in the per-seed figure as the same three-seed reference mean. Shading spans model seeds; it is not a confidence interval.

One personal A100 80GB worker, 30-minute cap, no retries. Raw predictions, selection traces, source snapshots, plan and checks are released under raw/. Regenerate with `python scripts/summarize_beta_schedule.py --batch alex_261202_beta_schedule_153708`.

## Results

Only seed 185 selects a head (zero-indexed L3H3). Its 64k MSE falls from 4.1316e-4 to 2.3711e-4 with turn-on 512 and 2.3105e-4 with turn-on 1,024, reductions of 42.6% and 44.1%. The constant-half control gives 3.4069e-4, a 17.5% reduction. Seeds 186 and 188 select no heads and their selected-head predictions are exactly unchanged. The all-head schedule worsens every seed, producing mean 64k MSE 2.3619e-2 versus 4.1855e-4 originally. The Transformer mean is 4.5586e-5.

The measured worker execution was 429.4 seconds, and the Modal app has stopped. All 15 conditions completed. Baseline predictions reproduce saved parent predictions exactly for seeds 185/188; seed 186 has RMS forecast difference 8.52e-4 and 0.49% higher 64k MSE than its historical evaluation. All intervention effects use the freshly reevaluated paired baseline.
