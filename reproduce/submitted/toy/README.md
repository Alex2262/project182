# Section 4.5 · Writing in proportion to accumulated strength

`python3 reproduce/submitted/toy/verify.py` checks eleven original result files and prints both comparisons. It uses the Python standard library. Add `--check-bayes` in the training environment to regenerate the 96 validation series and check all four reported Bayesian errors. The toy experiments use the authors’ own cohorts, distinct from the main 2,048-series validation cohort.

### Gates and write schedules trained from scratch

Seven archived runs cover the baseline, position clock, and accumulated-write counter at seeds 1 and 2, plus one memory-gate run at seed 1. Each has two layers, width 64, four heads, 128 training transitions, batch 32, and 600 Adam steps. Evaluation uses the same 96 series (seed 31337) and measures MSE against the oracle mean. At 2,048 transitions the counter reaches **0.2471× and 0.5284×** baseline MSE. It improves on the clock by **19.83% and 7.28%**. The seed-1 memory-gate MSE is **0.9972×** baseline MSE. The original JSON files store prediction errors. Gate coefficients were printed during training and are absent from those files. [Author’s original results](https://github.com/Alex2262/project182/tree/1ee9798bf923a0ab5d1e2b5392680d32fe2fd23e/experiments/lms_schedules_toy/results/su)

The original two-layer weight files were not present in the author’s published experiment directory. To regenerate checkpoints on CPU, run these commands from the repository root in a Python environment with NumPy, SciPy and PyTorch 2.5 or newer. The script writes new weights and scores under `toyruns/su/` and prints the learned gate coefficients for the gate arm. To score a saved two-layer weight file on the same 96 series, add `--eval-from PATH` to its arm/seed command. Runs started without a checkpoint train from their seeds. Library and hardware differences can change the fitted parameters.

```sh
cd reproduce/submitted/toy
for seed in 1 2; do
  for arm in base pos evid; do
    python scripts/state_update.py --arm "$arm" --seed "$seed" --steps 600
  done
done
python scripts/state_update.py --arm gate --seed 1 --steps 600
```

### Frozen position clock versus accumulated writes

This is a separate four-layer, width-128 experiment. On each of 64 paired series, the first 2,048 transitions form the earlier history, followed by 256 recent transitions and one of two 512-transition evidence blocks. The packets end at the same observation. The source scales the early observations by 0.3 in the weak condition. Both schedule variants slow writing and forgetting on all four heads. The position clock uses elapsed time. The other clock uses cumulative raw write strengths, calibrated on a separate 32-series sample. The reported response reduction is one minus the strong/weak ratio of mean absolute forecast differences. [Frozen evaluation source](https://github.com/Alex2262/project182/blob/1ee9798bf923a0ab5d1e2b5392680d32fe2fd23e/experiments/lms_schedules_toy/scripts/tt_evidence.py)

The four published summaries give the following checks. Write-total change is the percentage increase from weak to strong. The final column is the counter’s response reduction minus the position clock’s, in percentage points.

| Seed | Write-total change | Difference in reduction |
|---:|---:|---:|
| 1 | 4.05% | −1.06 |
| 2 | 1.85% | −0.14 |
| 3 | 0.95% | −0.06 |
| 4 | 2.45% | −0.28 |

Seeds 2–4 support the ranges quoted in the paper after rounding. Including seed 1 gives the wider range shown here. The summaries contain aggregate scores and sufficient totals for this table. Individual series predictions and checkpoint hashes were absent from these original summaries. [All four original frozen summaries](https://github.com/Alex2262/project182/tree/1ee9798bf923a0ab5d1e2b5392680d32fe2fd23e/experiments/lms_schedules_toy/results/ev)

To rerun the frozen evaluator from this folder, use `python scripts/tt_evidence.py exp8 path/to/frozen-toy.pt exp8-rerun.json` with a matching four-layer toy checkpoint. Both experiments generate their synthetic data locally. The recurrence, random sampler and scoring come from the authors’ source. The portable copy supplies its projection, convolution and normalization parameters with ordinary PyTorch layers, mirroring the FLA v0.6.0 constructor. All reported archival scores come directly from the original JSON files. [Original source tree](https://github.com/Alex2262/project182/tree/1ee9798bf923a0ab5d1e2b5392680d32fe2fd23e/experiments/lms_schedules_toy) · [FLA parameter definition](https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/layers/gated_deltanet.py)
