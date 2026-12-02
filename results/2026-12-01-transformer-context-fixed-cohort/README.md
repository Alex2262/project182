# Transformer training-context comparison

Six existing 1k/2k/4k checkpoints (seeds 185/186) reevaluated on the canonical 2,048-series cohort, seed 93090003. The 512-trained baselines reuse the verified predictions from the previous canonical evaluation. All reference arrays match the protocol exactly and all complete-stream hashes agree. Frozen weights are unchanged. No training was performed.

The primary plot shows seed means and ranges, with a separate two-panel plot for individual seeds. Every model uses full history, at identical nested queries from 512 through 64k. All checkpoints received 327.68M training positions and 2,500 steps. This matches tokens and steps, not attention FLOPs or the number of independent series.

The old 512-series-cohort plots remain historical artifacts; they are not combined here. New evaluations use two personal A100 80GB workers, three checkpoints each, with 30-minute limits and no automatic retries. Reused 512-model evaluations were on H100 with the same BF16 policy. See summary.json for source paths and hashes.

Regenerate with `python scripts/summarize_transformer_context_fixed.py --batch alex_261201_transformer_context_eval_211737`.
