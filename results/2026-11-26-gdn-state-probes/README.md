# Frozen recurrent-state probing

- Readout receives supervised Bayesian targets and explicitly forms a_hat times observed y; not a zero-training forecasting method.
- Linear accessibility does not establish causal use; a failed probe does not establish absent information.
- Recurrent matrices only; convolution caches are excluded.
- Per-length probes specialize to the evaluation history length.
- Uncertainty bands cover test-series sampling, not fitting-set or model-seed variation.
- 131072 raw recurrent features and 1024 fit series; limited probe data can constrain performance.
- Adding features can worsen a fitted probe through estimation and regularization effects; it cannot remove information from the underlying state.
- Many fits select the lowest tested penalty; the probe hyperparameter search is finite.

Ridge probes use all recurrent matrix entries, centered using fitting-series means and normalized by a single fitting RMS per head. Penalties are selected on 256 separate tuning series. Posterior-mean and log-variance targets are functions of observed histories, without using true latent coefficients. The latent coefficient is used only for evaluation. The frozen models receive no optimization.

Main plot: state_information.png. Cross-length comparison: readout_transfer.png. Layer/head localization: layer_head_information.png. All numerical predictions and source snapshots are in raw/. Fitted ridge weights remain in the personal Modal artifact volume under each listed run. Raw states were temporary and can be regenerated from the checkpoint and data seed.
