# Brief component adaptation of 512-trained GDN

Five adaptation scopes x seeds 185/186/188/189/190. All parents have four layers, width 256, 2,500 base steps, fixed 512 histories and 327.68M base positions. Every arm receives the same 250 updates, 16 independent 8,192-transition series per update, 4 microbatches of 4, and 32.768M added positions. No resets or LoRA.

Fresh Adam (0.9,0.999), epsilon 1e-8, no weight decay, clip norm 1; peak LR 3e-5, 10-step warmup from 3e-6, cosine decay to 3e-6. No optimizer moments inherited. All-position noisy next-observation MSE, with no Bayes training targets. Shared adaptation stream seed 94030003; training data digests match all 25 runs.

Scopes: final-layer query projection only; final-layer g_proj/o_norm/o_proj; final-layer MLP only (norms frozen); final-layer a_proj/A_log/dt_bias/b_proj; full model. The scalar head is frozen in the four targeted arms. Recurrent matrices at eight histories, on the same first eight validation series, are verified bitwise unchanged at updates 25/50/100/250 for query/output-processing/MLP arms; lower three layers remain unchanged for update-gate arms. This does not claim query-convolution caches are unchanged. Exact parameter names and counts are in manifests and verification.json.

Validation at updates 0/25/50/100/250 uses 512 fresh series, seed 93040001. Primary final test is predeclared step 250 on 2,048 separate series, seed 93040003; parent predictions are evaluated on the identical final test series. No test-based checkpoint or learning-rate selection. Histories are 512/1k/2k/4k/8k/16k/32k/64k. 16k-64k exceed the adaptation history. Bootstrap intervals use paired test-series resampling within each checkpoint and do not include training-seed uncertainty.

These are equal-data/equal-step intervention comparisons with unequal parameter counts and potentially different optimization difficulty. A successful targeted repair identifies a sufficient repair location, not necessarily the original cause of error. Without a reset/short-context continuation control, improvements cannot be attributed exclusively to longer-history exposure rather than additional training.

## Final 64k test results

| Adaptation | Mean MSE | Reduction from parent mean |
|---|---:|---:|
| Query only | 0.000273811 | 41.6% |
| Memory-output processing | 0.000272654 | 41.8% |
| Final MLP only | 0.000280283 | 40.2% |
| Memory-update gates | 0.000343647 | 26.7% |
| Full fine-tuning | 0.000144196 | 69.2% |

Main plots are adaptation_history_mean, adaptation_history_all_seeds and adaptation_progress. Supporting plots show seed-level error ratios and training losses. Raw predictions, references, logs, source snapshots and configuration are in raw/. Model/optimizer checkpoints remain on the personal Modal volume under forecast_reference_train/<run>/state_step_<step>.pt.

Reproduction: fetch with scripts/fetch_forecast_component_adapt.py --batch alex_261126_gdn_component_adapt_174704 then run scripts/summarize_forecast_component_adapt.py with the same --batch argument (NumPy and Matplotlib required).
