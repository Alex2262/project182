# GDN memory diagnostics

Original fixed-512 GDN and the 16k K+a_proj adaptation after 1,000 steps; seeds 185/186/188. Personal Modal inference only. Four original/adapted K/a_proj parameter combinations evaluated on the same 512 fresh AR(1) series, data seed 93050003. Sixteen of those series traced through all four layers and four heads at 16k and 64k.

Age decomposition partitions the source term beta*v*k^T by write time, then propagates each band using all subsequent alpha*(I-beta*k*k^T) updates on the recorded input streams. The bands reconstruct the recurrent matrix and pre-normalization head readout. This is a conditional linear decomposition within each layer, not an attribution through the entire nonlinear model. Recent writes may encode much older observations. State and readout norm ratios are not additive information fractions; cancellation can make them exceed one. A nonzero readout contribution need not improve the forecast.

Survival is the norm at query divided by the band's norm at its final write. The scalar-only control suppresses delta-rule overwriting during subsequent propagation. It is an analytical reference on fixed activations, not a separately evaluated forecaster. For group plots, head matrices and readouts are concatenated before norms and per-series ratios; lines average series and seeds and bands span seed means. There are only 16 diagnostic series per seed.

Shared-input comparisons run original and adapted projections on identical recorded layer inputs, with the frozen short convolution and exact key normalization. They isolate direct branch changes from changes in upstream hidden inputs. Both original-input and adapted-input measurements are released; the figure uses original inputs.

Parameter reversions preserve all other tensors. Their accuracy tests dependence on jointly adapted parameters, not how separately optimized K-only or a_proj-only models would perform. No fitting, checkpoint selection, or gradient updates occur. Predictions, per-head measurements, verification checks, source snapshots, and resolved configs are included.

{
  "max_state_relative_error": 0.001331959618255496,
  "max_readout_relative_error": 0.0026978477835655212,
  "max_instrumentation_prediction_difference": 0.0
}

## Findings

At 64k, mean forecast MSE over the three seeds and 512 fresh series is 4.0727e-4 for the original model, 6.8192e-5 with jointly adapted K and a_proj, 2.3251e-4 after restoring original a_proj, and 4.6921e-4 after restoring original K. Both reversions worsen the jointly adapted model in every seed. These hybrid checkpoints test dependence within the adapted solution; they are not separately trained single-component adaptations.

The final-layer age decomposition differs substantially by seed. For writes 8k–32k steps old, seed 185's relative state norm changes from 0.294 to 0.343, while its relative head-readout norm changes from 0.0458 to 0.270. Seeds 186 and 188 instead show large increases in both surviving state and readout contribution. After adaptation, the oldest 32k–64k write band remains substantial in seed 185 but small in the other two seeds. These observations support changes in both retention and readout alignment; they do not identify one universal explanation for the forecast plateau.

Mean squared key-key cosine at lag 8k increases in the final layer in all three seeds, while raw query-past-key squared cosine decreases. A simple explanation based on reduced average key overlap is therefore unsupported. These raw geometric summaries omit the intervening recurrent updates.

Use final_layer_by_seed.png for the survival/readout comparison, parameter_reversions.png for the forecast intervention, and final_layer_key_geometry.png for raw geometric diagnostics. The remaining figures show all layers and direct projection changes on shared inputs. Paired bootstrap results are in paired_reversions.json; their resampling measures series uncertainty within each seed, not uncertainty over trained models.

All three successful workers ran on personal Modal A100 80GB GPUs and completed; their recorded execution time totals 0.2931 worker-hours. Instrumentation left forecasts unchanged. Maximum relative reconstruction errors were 0.1332% for states and 0.2698% for head readouts. The 16 traced series per seed provide exploratory diagnostics; forecast comparisons use all 512 series.
