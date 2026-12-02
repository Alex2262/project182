# Final-layer projection adaptation and matched baseline evaluations

35 new adaptations: K, V, QK, QV, KV, QKV, and joint readout (Q + g_proj/o_norm/o_proj + MLP), each on seeds 185/186/188/189/190. Only the listed final-layer parameters change. Short-convolution weights, alpha/beta parameters, norms outside o_norm, scalar output head, and lower layers remain frozen. Every adaptation uses the same recipe and stream as the previous 25 runs: 250 steps, 16 x 8,192 positions per step, microbatch four with four accumulations, 32.768M added positions, fresh Adam, peak LR 3e-5, ten-step warmup, cosine decay to 3e-6.

Three existing 512-trained Transformer seeds 185/186/187 and five 4k-trained GDN seeds are evaluated without weight changes. All final comparisons use identical 2,048 test series, seed 93040003, at histories 512 through 64k. The prior adaptation arms are reused from the previous results with exact reference-array and data-hash checks. Final endpoint is fixed step 250; validation curves use a distinct 512-series cohort.

Frozen-parameter hashes are verified. The joint-readout recurrent matrices are bitwise unchanged on the diagnostic series at every logged checkpoint; the lower three recurrent layers remain unchanged for every new arm. Bootstrap intervals resample paired test series within seed; they do not quantify training-seed uncertainty. Plotted bands show seed ranges.

These comparisons identify sufficient repair locations under one adaptation schedule. Parameter counts and optimization difficulty differ between arms. There is no short-history continuation control, so benefits combine extra training and longer-history exposure.

## Mean 64k error

| Condition | MSE | Model seeds |
|---|---:|---:|
| Original GDN · train 512 | 0.000468638 | 5 |
| Q only | 0.000273811 | 5 |
| K only | 0.000212398 | 5 |
| V only | 0.000274206 | 5 |
| Q+K | 0.000203076 | 5 |
| Q+V | 0.000255878 | 5 |
| K+V | 0.00019801 | 5 |
| Q+K+V | 0.000192475 | 5 |
| Joint readout (Q + output + MLP) | 0.000253531 | 5 |
| Full fine-tuning | 0.000144196 | 5 |
| GDN · train 4k | 0.000109447 | 5 |
| Transformer · train 512 | 4.02964e-05 | 3 |

Reproduce with `scripts/summarize_forecast_projection_adapt.py --batch alex_261126_gdn_projection_adapt_181450`. Raw new artifacts are in `raw/`; previous artifacts are referenced in `summary.json`. Weights remain on personal Modal.

All 43 jobs finished successfully on personal Modal; no jobs were relaunched. Local monitoring lost connectivity, producing misleading transport-error statuses. Final statuses were reconciled from remote manifests and verified artifacts; see execution_status.json.
