# History-gradient implementation benchmark

This is an implementation benchmark, not a forecasting experiment. The single personal A100 80GB worker completed in 514.3 seconds. No scientific training runs were restarted.

All three arms passed output and parameter-gradient comparisons against the original segmented implementation. The largest FP32 forward discrepancy was 2.27e-6; the largest relative gradient discrepancy was 7.27e-6. Full carry propagated gradients across the 512-step boundary; detached carry and reset blocked them. Full and detached carry produced identical BF16 forward predictions. Parameters remained unchanged under LR=0.

## Timing

Six steps per arm, excluding the first from the median. Batch 8, microbatch 2, four accumulation passes, 16,384 transitions, 4 layers x width 256. Timings include backward, clipping and Adam; data generation is measured separately.

| Arm | Warm step (seconds) | 1,000 steps including data generation (minutes) | Current complete protocol projection (minutes) |
|---|---:|---:|---:|
| full | 1.686 | 30.9 | 65.1 |
| detach | 1.572 | 29.0 | 63.2 |
| reset | 0.179 | 5.8 | 40.0 |

The original segmented full-gradient implementation measured 4.843 seconds/step. Its optimized counterpart is 2.87x faster in this short timing sample. Warm step times varied; these are feasibility estimates, not sustained-throughput guarantees.

The 128-series evaluation took 44.63 seconds, including data preparation. The projection scales this to five 256-series validation passes and two 2,048-series test passes, then adds three minutes for startup/checkpoint overhead. This yields about 65 minutes for the full-gradient arm, exceeding the previous 45-minute cap. The projection may include compilation overhead from the evaluation sample.

Next operational change to consider: separate training and evaluation into bounded workers, and evaluate each unchanged parent checkpoint once per seed rather than once per arm. Preserve the same data, steps, targets, loss normalization, and final evaluation cohort. This has not been launched.

The launcher and all source hashes are preserved alongside the raw benchmark result and resolved plan.
