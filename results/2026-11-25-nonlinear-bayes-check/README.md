# Nonlinear forecasting task checks and proposed runs

No GPU jobs or model training were launched. All feasibility checks ran locally on CPU. The twelve configurations in `proposed_runs.json` are proposals for review; the nonlinear generator and reference still need to be connected to the existing fixed-512 trainer before execution. There is no launch entry point in these check scripts.

## Task

For d in {8,32}, each series draws independent a_k,b_k ~ N(0,1), k=1,...,d/2. Its fixed transition function is

f_d(y) = sqrt(2/d) sum_k [a_k cos(2 pi k y/8) + b_k sin(2 pi k y/8)].

y_0=0 and y_{t+1}=f_d(y_t)+epsilon_t, with independent epsilon_t ~ N(0,0.25).

The feature vector has squared norm one at every input, so the prior variance of f_d(y) is one at every fixed y. Dimension32 introduces both additional unknown coefficients and higher frequencies; it is a broader task-complexity comparison rather than an isolated state-capacity ablation. The deterministic transition function is bounded for every finite coefficient vector. Gaussian observation values themselves are not bounded. The model receives raw transition pairs (y_{t-1},y_t), never the Fourier features or coefficients.

## Exact full-history reference

With G_t=sum_{s=0}^{t-1} phi(y_s)phi(y_s)^T and b_t=sum_{s=0}^{t-1} phi(y_s)y_{s+1}, the coefficient posterior is Gaussian with covariance C_t=(I+G_t/0.25)^(-1) and mean mu_t=C_t b_t/0.25. The Bayes forecast is phi(y_t)^T mu_t. Its conditional estimation risk is phi(y_t)^T C_t phi(y_t); the oracle mean used for scoring is f_d(y_t).

These expressions apply to the full path starting at deterministic y_0=0. A cropped history's first value is informative about the coefficients, so merely resetting this Gaussian posterior to the prior would not be an exact suffix-conditioned Bayes reference. The proposed model evaluation compares full-history and latest-512 replay directly, using the exact full-history Bayesian curve as its reference.

Effective dimension is trace(G_t (G_t+0.25 I)^(-1)) = d-trace(C_t). This diagnoses statistical complexity on the observed trajectories; it is not a required neural state dimension.

## Results

Two independent cohorts of512 series, seeds920100000 and920100001, were evaluated at histories64 through65,536. Both cohorts are now task-development data, not untouched confirmation sets. Means below pool1,024 series.

| Features | Bayes MSE at512 | At16k | At64k | Improvement512 to16k |
|---|---:|---:|---:|---:|
| 8 | 0.00414577 | 0.000123084 | 0.0000287073 | 33.68x |
| 32 | 0.0139057 | 0.000527223 | 0.000101957 | 26.38x |

Effective dimensions at512 average7.13 and24.27. Sampled-series mean errors have some large contributions from uncommon trajectories, especially at dimension32; the figure reports standard errors and also plots conditional posterior risk. Query values change with history, so pointwise monotonicity is not guaranteed. Both independent cohorts show a large512-to16k reduction for both tasks.

![Bayes history curves](bayes_history.png)

Checks passed for unit feature norms, deterministic prefix preservation, and batch posterior agreement with an independently implemented sequential Gaussian update. Reference calculations use float64. `primary/` and `replication/` contain per-series predictions, oracle means, posterior risks, parameters, and metrics. Observations can be regenerated from the task source and seeds.

## Proposed model runs

Twelve fresh runs: d8/d32 x Transformer-NoPE/GDN x seeds185/186/187. Training remains4 layers, width256,4 heads, MLP768; context512; effective batch256, four microbatches of64;2,500 steps;327,680,000 prediction positions;640,000 independent series. Peak LR1e-4, initial and final LR1e-5, warmup8,192,000 positions (2.5% of budget), then cosine decay. Adam beta=(0.9,0.999), epsilon1e-8, weight decay0, clip norm1. BF16 backbone, FP32 weights/optimizer/readout/loss; TF32 disabled. GDN and Transformer implementations remain the existing reference backbones, unchanged.

Training data seeds410300000,410400000,410500000 correspond to model seeds185,186,187. Each256-series block uses data_seed+block_index. Corresponding architectures see identical streams; parameters are resampled for each series. No history-length mixing, carry continuation, or resume checkpoint is proposed.

Evaluate both architectures on512 primary-cohort series at512,1k,2k,4k,8k,16k, with full history and latest512 replay. Model evaluation at32k/64k is not included in this first twelve-run proposal; the Bayes-only check went that far to establish further headroom. Save checkpoints at625,1250,1875,2500 steps and quick512 validation every125 steps. The same327.68M-position budget is an initial controlled comparison, not a guarantee of convergence on a harder task.

Personal Modal only, one H100 per run, up to10 simultaneous workers,4 CPUs,16GiB RAM. Worker timeout2700s, training soft limit2160s, overall work soft limit2600s, no automatic retries. Runtime for the nonlinear neural training has not yet been measured. W&B stays in alexander-tian-ucb/project182.

`proposed_runs.json` and `proposed_configs/*.json` contain exact settings. Reproduce the CPU checks with scripts/check_nonlinear_bayes.py and aggregate with scripts/prepare_nonlinear_proposal.py. The nonlinear source is src/forecast_nonlinear_data.py.
