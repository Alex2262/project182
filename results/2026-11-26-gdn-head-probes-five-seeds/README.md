# Complete five-seed single-head probe comparison

Twenty frozen GDN checkpoints: training histories 512, 1k, 2k, 4k and seeds 185, 186, 188, 189, 190. The six new 1k/2k checkpoint probes use exactly the original feature extraction, source hashes, fitting cohort, tuning cohort, test cohort, ridge grid and selection criterion.

Each of 16 recurrent heads is probed independently at each of eight histories from 512 to 64k. The displayed head is selected separately at each history by tuning coefficient MSE. This is not selection by test forecast error. Coefficient fits target the Bayesian posterior mean, and forecasts multiply the decoded coefficient by the observed current y. Fits use 1024 series; tuning uses 256; evaluation uses 512 disjoint series.

The solid GDN curves here use the probe-test cohort, seed 930200000, not the repeatedly inspected training-validation cohort. The dashed curves require supervised fitting at the displayed history length; they are diagnostic decoders, not a training-free correction. Head identity may change with history. No residual, nonlinear, combined-head, or forecast-weighted probe has been added. Mean-only controls and fixed-512 readout transfer predictions are preserved in raw artifacts. Shuffled-label fits remain those in the earlier 14-checkpoint batch; no additional shuffled fits were launched.

The six new runs are in raw/. Earlier raw sources are listed in summary.json. The latter includes paired test-series bootstrap intervals for the 64k probe/model MSE ratio; these condition on the fitted probe and selected head.
