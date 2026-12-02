# Targeted reset-position sweep on fresh series

Eight frozen GDN checkpoints: training contexts 512, 1024, 2048, 4096 and training seeds 185, 186. The new evaluation cohort has 512 independent AR(1) series, seed 920100000; the earlier cohort used 920000000. All checkpoints use identical fresh series and a fixed query at transition 65536.

Reset layer 4 head 2 or head 4 independently, leaving 512, 1024, 2048, 4096, 8192, 16384, or 32768 transitions before the query. Other states and all parameters/gate rules remain unchanged. Controls carry all state, reset all recurrent state while keeping convolution caches, or replay only the visible suffix from fresh state. At a 65536-transition recovery window the reset is before all observations, so every condition equals full-history prediction by construction.

The same two heads and the 4096 recovery window were selected before this cohort was evaluated. That comparison is the fresh-cohort confirmation. The position sweep and any best-window selection remain exploratory. This does not add independent training seeds.

- head_position_effects: error relative to matched normal carry, per training context and seed. Both axes use logarithmic scales; below one is better. Shaded intervals are paired bootstrap intervals across independent series, not across trained models.
- position_accuracy: absolute conditional-mean MSE and fresh-window replay controls. Both axes are logarithmic.
- confirmation_4k: original and new cohorts at the prespecified reset position.
- metrics.csv: every condition; confirmation_4k.csv: old/new comparison.
- raw: exact predictions, reference values, source snapshots, resolved configs and implementation checks.

Bootstrap intervals use 1000 paired resamples with seed 261126. They are pointwise percentile intervals, not simultaneous intervals or corrections for choosing the best result. Selective heads can receive old information from other retained states. No retraining or alpha/beta interventions occur in this sweep.
