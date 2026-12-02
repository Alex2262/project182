# Frozen final linear-head refits

Ten frozen GDN checkpoints: training histories 512/4096, seeds 185/186/188/189/190, 2,500 training steps and 327.68M training positions. Fresh AR(1) data seed **93030003**, 4,096 fitting / 1,024 tuning / 2,048 test series, split by series identity and shared across checkpoints.

The exact 256-dimensional input to the native output layer is captured. Only a new affine forecast head is fitted, with no external query or coefficient factorization. Three independent fitting histories (512/4096/65536), each one endpoint per series. Every reader is evaluated at all eight histories 512 through 65536. Fitting and tuning for the short reader never use long-history labels or features. Bayes forecast targets provide denoised supervision; this is a representation diagnostic, not a replication of original noisy-target training.

Fit-only coordinate standardization (standard deviation floor 1e-6), unpenalized intercept, float64 SVD ridge. Objective mean squared error + lambda times squared standardized weight norm. Lambda 0 and 1e-8 through 10, selected on tuning error at fitting history. Main fits use 4,096 series; nested 1,024/2,048 fits check sample sensitivity. No test-based fallback or decoder selection. Scalar affine calibration uses identical splits and rules.

`final_head_all_seeds` preserves individual outcomes. `final_head_mean` shows mean and min/max across seeds for both oracle-mean error and squared distance to Bayes. `fit_history_transfer` shows error ratios to native GDN; below one improves. `fitting_data_curve` and `calibration_control` are supporting checks. Paired bootstrap intervals in summary.json condition on each fitted decoder and its tuning selection; they do not quantify training-seed uncertainty.

Released raw predictions, references, selected weights, fitting metadata, source snapshots, and resolved configurations support every figure. Complete hidden feature arrays remain on the personal Modal volume in each run directory as hidden_features.npz. No backbone parameters were changed. Checkpoint hashes, frozen-parameter hashes, shared cohort hashes, native-output reconstruction, and streamed/uninterrupted inference are checked.

Regenerate with `python scripts/summarize_forecast_final_head.py --batch alex_261126_gdn_final_head_171908` after fetching the run artifacts into outputs/forecast_reference_train_control.

## Main outcomes

At 64k evaluation, averaged over all five model seeds:

| Backbone training history | Original | Head fit at 512 | Head fit at 4k | Head fit at 64k |
|---|---:|---:|---:|---:|
| 512 | 4.610e-4 | 3.935e-4 | 2.747e-4 | 2.643e-4 |
| 4k | 1.109e-4 | 1.354e-4 | 1.040e-4 | 8.685e-5 |

Values are MSE against the true conditional mean; Bayes is 4.283e-6. The 64k-fitted head improves all ten point estimates, with paired 95% test-series bootstrap intervals favoring refitting in nine of ten checkpoints. Training-4k seed 186 has only a small inconclusive gain. A 512-fitted head improves 64k forecasts in all five training-512 checkpoints but worsens the point estimates in all five training-4k checkpoints.

Terminal readout changes explain an avoidable part of the error, but the tested refits do not close the training-context gap. The 512-trained backbone with a 64k-fitted head remains worse than the original 4k-trained backbone on average. This does not prove missing information in the hidden vector or recurrent state. Fitting-data curves continue improving from 2,048 to 4,096 fitting series; asymptotic decoder performance is unresolved.

`forecast_summary` is the compact main plot. Scalar 64k calibration reduces mean 64k error by 26.7% (training 512) and 4.1% (training 4k), versus 42.7% and 21.7% for the full final-hidden readout. These comparisons use extra Bayesian supervision at the fitting history.
