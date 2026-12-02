# Nonlinear forecasting replication

Two Fourier-transition tasks (8 and 32 features), seeds185/186. Four layers, width256. Sixteen training jobs: four 4k-from-scratch baselines, twelve 16k adaptations (full, all keys, all keys plus one shared log-decay scalar). Four frozen Transformer evaluations.

Base training uses2500 steps and327.68M positions. Adaptation starts from existing512-trained parents, adds1000 steps and131.072M positions. These separately trained baselines and adapted models have different cumulative budgets. The resolved recipe field specifies this run; training fields retained from source manifests describe parent training. Fresh Adam; all-position noisy-target MSE; fixed schedules; no checkpoint selection. Adaptation streams match across arms and seeds within each task, verified by data hashes. All runs use personal A10080GB.

Shared fresh evaluation:2048 series seed93070003, separate512-series validation93070001. Exact full-history Gaussian posterior in known Fourier features, evaluated in float64 and checked against sequential Bayesian updating. Models see raw transitions, not Fourier features. Main metric is error against the true conditional mean. No suffix Bayes curve is claimed. Curves show means and ranges over two training seeds; ranges are not confidence intervals. Final checkpoint is primary. Numerical starting-prediction differences are recorded, not assumed absent.

Parameter swaps cross original/adapted keys with zero/learned shared decay scalar from each jointly trained checkpoint, with all other parameters verified fixed; fresh state for every prediction. No additional optimization. Raw predictions, training logs, source snapshots and resolved configurations are included.

## Findings

At 64k, mean K-only / K-plus-scalar / full-adaptation errors are 0.003182 / 0.003106 / 0.002255 for 8 features and 0.016621 / 0.014864 / 0.009014 for 32 features. The scalar reduces K-only error by 2.4% and 10.6%, respectively; its effect has opposite signs across the two 8-feature seeds. Full adaptation has 27.4% and 39.4% lower error than K-plus-scalar. Restricted adaptation transfers, but near-equivalence to full tuning on AR(1) does not. Both architectures retain a large gap from the Bayesian reference; the Transformer also plateaus on these tasks.

In all four nonlinear seed/task combinations, transplanting the learned decay scalar onto original keys worsens 64k error; the jointly adapted keys and scalar perform better together than either swapped component. These swaps test dependence of the jointly trained solution on its components. The adapted-keys/original-decay swap is not the independently trained K-only control.

Adaptation arms match added observations, steps, schedules and parent checkpoints. Baseline-versus-adapted comparisons differ in cumulative training positions. Without a short-context continuation control, improvement over the parent cannot be attributed solely to training context.

## Execution and provenance

Three original 32-feature workers crashed with native SIGSEGV before a training step (full adaptation seed185, 4k baseline seed186, K-only adaptation seed186). All three were retried with explicit user approval, on the same A10080GB configuration and identical scientific settings. The retry plan maps each replacement to its original run. All 16 training conditions and four Transformer evaluations finished. A separate local monitoring connection error for the 8-feature baseline seed185 did not stop its worker; that run finished without resubmission.

The `recipe` object is authoritative for each new run. Inherited `training` fields describe parent training; the inherited `data.loss` description may still mention 512 positions. The released worker uses all positions at `recipe.length`, as verified by completed step and position counts. Raw manifests are preserved. Starting-prediction differences across adaptation implementations are recorded in summary.json (maximum relative MSE difference below 0.6%); swapped comparisons use the matching scalar implementation.
