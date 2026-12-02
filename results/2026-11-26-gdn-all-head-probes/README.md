# Independent probes of all GDN recurrent heads

14 frozen checkpoints: 512/4k training contexts with seeds 185,186,188,189,190; 1k/2k with seeds 185,186. All sixteen recurrent heads are probed individually using the unchanged linear ridge protocol. Data seed 930200000 gives 1024 fitting, 256 tuning and 512 independent test series, disjoint by series. No fitting uses test labels.

## Figures

- all_heads_64k: all-head error ratios; stars select a head using tuning coefficient error.
- selected_head_history: original forecasts, tuning-selected probes fitted per length, and Bayes.
- label_controls: correct versus shuffled fitting labels for the same selected head at 64k; mean-only ignores state.
- head_readout_transfer: one head and readout selected at 512, then frozen across history lengths.

## Interpretation limits

- Supervised diagnostic decoders; not test-time optimization on evaluation series.
- Coefficient and log-variance targets derive from observed histories. Latent a is used only for scoring forecasts.
- Forecasts explicitly multiply the decoded coefficient by the observed current y.
- Head selection and regularization use tuning coefficient error, not test error.
- Per-length probes are not a universal readout.
- Single-head ridge probes have 8192 features and 1024 fitting series; success shows linear accessibility, failure does not show absence of information.
- Shuffled fitting labels are one permutation, evaluated only at 64k. Tuning labels remain correct.
- State retention and original-model causal use are distinct claims.

The selected regularization grid remains 1e-7 through 1.0; no L1, group selection, or nonlinear probe was introduced. Bayesian posterior mean and log variance are separate regression targets. Their penalties are selected separately. Shuffled-label controls permute the 1024 fitting target pairs together, preserving true tuning/test targets, with permutation seed 930200001. Sources, reference arrays and predictions are in raw/. Full ridge weights remain in the personal Modal volume under the run names in the plans.
