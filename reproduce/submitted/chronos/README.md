# Chronos-Bolt zero-shot baseline

Section 4.1 and Appendix A evaluate Amazon’s pretrained Chronos-Bolt-mini on the paper’s AR(1) distribution. The checkpoint comes from the public [model repository](https://huggingface.co/amazon/chronos-bolt-mini). The experiments fit no weights.

From the repository root, recover all eight aggregate results with Python alone.

```sh
python reproduce/submitted/chronos/verify_chronos.py
```

To regenerate the 512 sample paths and verify every Bayes score offline, add `--recompute-bayes` (requires NumPy and SciPy).

The archived model-to-Bayes MSE ratio is 12.695 at 16 transitions and 1,092.539 at 2,048. Chronos MSE ranges from 0.1254 to 0.1947 across the eight lengths, with its lowest observed value at 256. The numbers support the paper’s rounded ratios and the absence of a steady decrease. The target is the noiseless conditional mean $a y_t$. At $t$ transitions the caller passes $t+1$ raw observations, $y_0$ through $y_t$, and requests the median forecast for the next value. The model accepts up to 2,048 values, so the last point uses $y_1$ through $y_{2048}$. The Bayesian reference uses every transition.

| Original script | Evaluation | Archived output |
|---|---|---|
| `chronos_ar1_tests.py` | 512 series, NumPy seed 0, nested histories of 16 through 2,048 transitions | `chronos_results.json`, field `error_vs_context` |
| `sign_check.py` | 1,024 series, seed 1, MSE by coefficient sign at 64, 256, 1,024 and 2,048 transitions | The original script printed its results. No original sign-split output accompanies the authors’ archive. |

These are separate sets of simulated paths drawn from the same task distribution as the paper’s main models. Chronos and Bayes receive paired histories within each set. The original JSON also records exploratory packet tests at shorter lengths. The paper’s packet figures use the protocols documented elsewhere in this release.

## Original evaluation source

The scripts and aggregate JSON are byte-for-byte copies of the [authors’ archived experiment](https://github.com/Alex2262/project182/tree/1ee9798bf923a0ab5d1e2b5392680d32fe2fd23e/experiments/lms_schedules_toy). Both scripts load the upstream model by name; the historical environment and weight revision were unrecorded. For an independent CPU replay, install the upstream `chronos-forecasting` package and SciPy in a clean environment and run the commands below. The aggregate script writes its result in the working directory. The temporary directory keeps the archived result intact.

```sh
src="$PWD/reproduce/submitted/chronos"
run_dir="$(mktemp -d)"
(cd "$run_dir" && python "$src/chronos_ar1_tests.py" --model amazon/chronos-bolt-mini)
python "$src/sign_check.py"
```

## Independent CPU check

We reran the sign-split experiment from its original seed with an immutable [Chronos-Bolt-mini checkpoint](https://huggingface.co/amazon/chronos-bolt-mini/tree/251268337516a88e253628c43e1d26ec577b376b). At positive coefficients ($a>0.5$, 253 series), Chronos MSE falls 2.89-fold from 64 to 2,048 transitions, compared with 37.12-fold for Bayes. The paper rounds these to about threefold and 35-fold. For negative coefficients ($a<-0.5$, 235 series), Chronos MSE is 1.06 to 1.14 times the MSE of predicting zero across the four lengths.

To recover these scores from the individual forecasts without fetching a model, run the command below.

```sh
python reproduce/submitted/chronos/verify_sign.py
```

This requires NumPy. The pinned model also reproduces the aggregate experiment. Its Bayesian scores agree at all eight lengths. The maximum absolute difference in Chronos MSE is $5.33\times 10^{-9}$. The aggregate verifier compares both JSON files.

The archive includes the model forecast, the Bayesian forecast, the oracle target, and the sampled coefficient for each path. `sign_replay.json` records package versions, model-file hashes and the array hash. To repeat inference with the same published weights, download the two model files at the revision below. Run these commands in an environment with the packages listed in that JSON.

```sh
src="$PWD/reproduce/submitted/chronos"
run_dir="$(mktemp -d)"
hf download amazon/chronos-bolt-mini config.json model.safetensors \
    --revision 251268337516a88e253628c43e1d26ec577b376b --local-dir "$run_dir/weights"
python "$src/replay_sign.py" "$run_dir/weights" "$run_dir/scores"
python "$src/verify_sign.py" "$run_dir/scores"
```
