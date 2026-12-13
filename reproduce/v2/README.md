# Reproduce the V2 AR(1) results

Use the released predictions to check the paper on a laptop. To generate new predictions, download a model from the [V2 checkpoint release](https://github.com/Alex2262/project182/releases/tag/v2-paper-checkpoints). The 512-trained GDN used for the packet experiments is `v2-core-gdn-ctx512-s185.pt` for seed 185. The similarly named survey GDN has 64-dimensional value heads. The core GDN has 128-dimensional value heads.

## Check the figures and numbers on CPU

From the repository root, with Python 3.11 or newer:

```sh
cd reproduce/v2
python -m pip install -r requirements.txt
python verify_results.py
python reproduce_figures.py --output figures
python build_tables.py
```

The verifier recomputes ordinary and packet scores from the 20 survey prediction archives. It checks five reference-array hashes and reports which other comparisons can be recomputed from individual predictions. The adaptation study uses its own recorded cohort. The canonical 2,048-series cohort used throughout the survey is validation data.

For example, to score a single released prediction archive, including 2,000 paired bootstrap resamples over series:

```sh
python runtime/scripts/score_ar1_architecture.py \
  data/survey_predictions/alex_261207_ar1_mixer_v2_delta_net_l512_s185.npz \
  --out delta_seed185_scores.csv
```

## Download and load a trained model

The examples below run from `reproduce/v2`. Download directly from the release page or use the GitHub CLI:

```sh
gh release download v2-paper-checkpoints -R Alex2262/project182 \
  -p v2-survey-delta-net-l512-s185.pt -D weights
python checkpoint.py weights/v2-survey-delta-net-l512-s185.pt
```

Inspection requires PyTorch on CPU. The command verifies the release checksum and displays the architecture, seed, training length and original training-file checksum. The index covers the core models, matched-head survey and rich controllers. The six B/D gate corrections pair with separately released native GDN weights. A short CPU forward for those corrections and their exact prefix policy are documented in the [gate evaluator](gate/README.md).

Each forecaster file stores its named tensors and the model configuration needed for a strict load. To inspect them in Python:

```python
import torch
p = torch.load("weights/v2-survey-delta-net-l512-s185.pt",
               map_location="cpu", weights_only=True)
print(p["config"]["model"], list(p["model"])[:5])
```

## Regenerate predictions from weights

The published evaluation used Linux, Python 3.12, CUDA 12.8 and BF16 backbone arithmetic. Run the following in a dedicated environment on a compatible GPU. Triton was installed after PyTorch in the original environment.

```sh
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==5.6.2 fla-core==0.6.0 flash-linear-attention==0.6.0 \
  numpy==2.2.6 scipy==1.16.3 pyyaml==6.0.3 matplotlib
python -m pip install triton==3.7.1
export FLA_CONV_BACKEND=triton TRITON_F32_DEFAULT=ieee
python checkpoint.py weights/v2-survey-delta-net-l512-s185.pt --mode smoke
python checkpoint.py weights/v2-survey-delta-net-l512-s185.pt --mode canonical \
  --cache-dir ./ar1-cache --output ./predictions.npz
python runtime/scripts/score_ar1_architecture.py predictions.npz --out scores.csv
```

The smoke run forecasts two short synthetic series. Canonical evaluation generates all 2,048 complete series, replays the archived counterfactual lag tilts, checks observation and packet hashes, then scores nested prefixes from 512 to 65,536. It includes the two fixed-strength packets at arrival and 8,192 transitions later. The first run constructs a disk cache and needs several GB of host memory. The survey uses a whole-sequence forward. The rich-controller evaluator carries state in 512-transition chunks. Under a different inference backend or batch size, BF16 predictions can differ slightly. Check stored predictions when comparing with table values.

### Isotropic KDN only

The KDN model uses the authors' mixer and the FLA revision recorded in its training receipt. In its own environment, set up the original imports before using either entry point. The adapter checks the hashes of the imported mixer and kernel files.

```sh
mkdir -p vendor/kdn_mixers/lit_gpt
git clone https://github.com/ngocbh/kalman-delta-networks.git vendor/kdn
git -C vendor/kdn checkout --detach 53e437be8591521a508bb6a04cd5b26594a3d5ec
git clone https://github.com/fla-org/flash-linear-attention.git vendor/kdn_fla
git -C vendor/kdn_fla checkout --detach 4b02d15d6a68700181b180235be62a9fb95d2a38
touch vendor/kdn_mixers/lit_gpt/__init__.py
ln -s ../../kdn/lit_gpt/iso_kdn.py ../../kdn/lit_gpt/diag_kdn.py \
  ../../kdn/lit_gpt/kdn_ops vendor/kdn_mixers/lit_gpt/
export PYTHONPATH="$PWD/vendor/kdn_mixers:$PWD/vendor/kdn_fla"
```

## Retrain a survey model locally

The following entry point verifies the archived training source against each job's original SHA-256 record and prints all 20 configurations. A single run takes a new output directory. It uses the recorded initialization seed, data seed, optimizer and run budget, writes local logs, and checks its final training-data digest against the released receipt. The paper's jobs used one A100-80GB per run.

```sh
python train_survey.py
python train_survey.py --run alex_261207_ar1_mixer_v2_delta_net_l512_s185 \
  --output ./retrained-delta512-s185
```

The complete hyperparameters are in [survey_plan.json](data/survey_plan.json) and time, steps, sampler fingerprints and software versions in [survey_receipts.json](data/survey_receipts.json). The six training source files in `survey_training/` are the files archived by the original workers. For the separate full-scale decay-schedule study, the repository includes the [schedule implementation](../../src/forecast_decay_ablation.py) and [experiment settings](data/decay_full_scale/README.md). Its data directory includes the recorded results and manifests. The schedule-trained weights are a distinct set from the core and survey GDNs.
