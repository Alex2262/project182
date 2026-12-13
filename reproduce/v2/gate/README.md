# Frozen B/D gate corrections

These six coefficient files each pair with one 512-trained native GDN. Both corrections adjust forgetting and writing in the last layer using a learned projection of the current-key memory read, a bias and a position term. D also receives the log of one plus the accumulated regressor energy divided by the innovation variance. The evidence sum excludes the current transition. B and D were fit on packet-response errors.

With the checkpoint and correction assets in the current directory, run from the repository root using Python 3.11+, NumPy and PyTorch.

```sh
python reproduce/v2/gate/predict.py v2-core-gdn-ctx512-s185.pt gate-correction-B-s185.pt
python reproduce/v2/gate/predict.py v2-core-gdn-ctx512-s185.pt gate-correction-D-s185.pt --activate-after 32
```

The CPU implementation checks both files against their release hashes and returns the next-step forecasts for two short synthetic series. The expected outputs in `smoke_reference.json` come from the evaluator used to fit and score the corrections. They cover both the ordinary policy (correction active from the start) and a native 32-transition prefix followed by 32 corrected transitions. All six checkpoint pairs agree with the archived evaluator within $2.4\times10^{-7}$ absolute error on this check.

To predict on other observations, pass `--observations paths.npy` containing a floating-point array of shape `[series, observations]`. Each row yields one forecast after its final observed transition. The default starts the correction at the first transition. For the weak/strong packet experiment, use `--activate-after 8192` to keep the prefix native and enable the fitted correction as the packet arrives. This tokenwise FP32 implementation is intended for inspecting individual forecasts. The checked aggregate results and figure reproduction commands are in the [V2 guide](../README.md).
