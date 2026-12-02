# Selective recurrent-state resets

Four training contexts (512, 1024, 2048, 4096), two seeds (185, 186), frozen 4-layer width-256 GDN checkpoints. No optimizer or gate interventions.

Every condition predicts at transition 65536 on the same 512 validation series (seed 920000000). The split is at 61440, followed by 4096 ordinary transitions. Each condition receives an independent clone of the same prefix cache. The selective intervention zeros one recurrent head matrix, or all head matrices in one layer; convolution caches and other recurrent states remain intact. Controls carry all state, clear all recurrent state while preserving convolution caches, or replay the latest 4096 tokens with no prefix cache.

Additional implementation checks compare uninterrupted full history with split carry, and fully zeroed recurrent/convolution state with fresh replay. Source and cache shapes are saved; assertions verify only the selected state entries change and model parameters are unchanged. Metrics use the matched split-carry prediction as the denominator.

- head_effects: 16 individual-head reset error ratios, separately for both seeds.
- layer_effects: whole-layer resets and replay controls. Ratios below 1 improve accuracy.
- reset_accuracy: absolute MSE for the most informative displayed head and controls. The head is selected exploratorily on these same validation series.
- metrics.csv: per-seed MSE, error ratios, paired per-series differences and standard errors. Standard errors do not quantify variation across training seeds.
- raw: predictions, references, cache norms, exact configs, checks and source snapshots.

A reset head can receive old information from other retained states. No change after 4k recovery does not show that the head was unimportant earlier. Head indices need not have the same function across checkpoints. The training contexts match total positions and optimizer steps but use different independent-sequence batch sizes. Confirm any selected result on fresh evaluation series before making a general claim.

## Observed findings

For seed 185, clearing L4H4 reduces 64k error by 12.6%, 26.0%, 48.2%, and 9.6% for training contexts 512, 1024, 2048, and 4096. Whole-layer-4 reset has nearly the same effect. L4H4 resets have little effect in seed 186. For its 4096-trained checkpoint, resetting L4H2 increases error by 14.5%, close to resetting the whole fourth layer (14.7%). Earlier-layer resets have much smaller final-query effects after 4096 recovery transitions.

These results localize a harmful carried-state contribution in seed 185 and a useful contribution in the 4096-trained seed-186 model. They do not establish a shared faulty head across seeds or fully explain the advantage of longer-context training. The fresh-4k controls themselves improve with training context, so the advantage also remains when all checkpoints receive the same restricted history.

All eight split-carry predictions exactly match their uninterrupted controls; fully zeroed recurrent and convolution caches exactly match fresh replay. Previous full and suffix predictions are reproduced exactly. All model parameters are unchanged. No GPU workers remain running.
