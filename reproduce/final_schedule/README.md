# Reproducing the GDN schedule comparison

The stationary AR(1) experiment asks whether a schedule for writing and forgetting improves long-history forecasts after training on series of length 512. The release includes the predictions needed for CPU scoring and the sources needed to train independent models. Run these commands at the repository root.

## Regenerate the ordinary forecast results on CPU

```bash
python -m pip install numpy matplotlib
python scripts/score_final_schedule_ordinary.py
```

The scorer verifies the numerical-array checksums, computes mean squared error against the oracle conditional mean, and regenerates the per-seed table, summary table and plot in `results/2026-12-12-final-schedule-replication/`. Each relative error uses the corresponding unscheduled model on exactly the same series. The summary averages these ratios across the indicated training seeds. The result directory records coverage for each condition and the correspondence with the historical V2 controls.

## Prepare the training configuration on CPU

```bash
python reproduce/final_schedule/train.py --arm coupled_train --seed 185 --prepare-only
```

This step uses only the Python standard library. It verifies the source, protocol, selection and manifest digests from repository revision `941241665636b962bc17618cf6f8703831afca5d`. It prepares `config.json`, `local_plan.json`, `provenance.json` and a source snapshot under `outputs/public_schedule_reproduction/coupled_train_s185/`. All inputs come from this repository. No original checkpoint, scheduler, remote account or source-machine directory is needed.

## Train and evaluate on CUDA

The training stack was Python 3.12, PyTorch 2.10.0 with CUDA 12.8, FLA 0.6.0 and Triton 3.7.1. On a Linux host with a compatible NVIDIA GPU, install the packages in a fresh virtual environment. Triton was installed last in the original environment to override the version supplied by the PyTorch wheel.

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r reproduce/final_schedule/requirements.txt
python -m pip install --no-deps triton==3.7.1
python reproduce/final_schedule/train.py --arm coupled_train --seed 185
```

Run `--arm base`, `--arm coupled_train` and `--arm rls` for each of `--seed 185`, `186` and `188` to reproduce the final comparison. Each invocation trains one model from scratch, using the exact archived trainer. A completed output directory is preserved. Use a new `--out` parent for another attempt. The additional historical arms `split`, `alpha1_only` and `learned2` use the same command and their own verified archive manifests.

Every run uses four layers of width 256, four heads, 2,500 Adam steps, and 327.68 million training positions. Each step processes 256 series of length 512 in four microbatches. The learning rate warms to 1e-4 over 8.192 million positions and follows a cosine decay to 1e-5. The two trained schedules act on heads 0 and 1 in each layer and multiply the write gate by `min(1,16/t)`. `coupled_train` multiplies log retention by this same factor. `rls` sets retention to one on those heads from the first transition. The additional test-time condition applies the previously selected `sqrt(min(1,1024/t))` to writing and log retention on all heads of the matched baseline.

After training the script evaluates full-history forecasts on the same nested histories from 512 through 65,536, for each of the two 2,048-series cohorts (seeds `93090003` and `93093003`). Running `base` also evaluates the frozen test-time intervention on both cohorts. The checkpoint, training curve and comparison-cohort predictions appear in `train/<arm>_s<seed>/` within the prepared run directory. The confirmation predictions appear in `confirmation/`, alongside references and metrics. Separate packet procedures are distributed with the packet results.

### Verifying initialization

The public per-seed manifest fixes a digest of all initial parameter tensors. The wrapper constructs and verifies the initial network before allocating an optimizer. Some CPU implementations generate slightly different starting values with the same random seed. A matching PyTorch `state_dict` can be provided if this check fails. The wrapper still constructs the model normally to consume the original RNG sequence, then loads the tensors strictly and verifies the same digest before training. For the released seed-188 starting tensors, download `final-schedule-init-s188.pt` from the project checkpoint release and run

```bash
python reproduce/final_schedule/train.py --arm coupled_train --seed 188 \
  --initial-weights final-schedule-init-s188.pt \
  --initial-file-sha256 2d52a7c0f578ccd23147f35d5c3bd3ab475242ef6ae2234a26b006221d66ff1f
```

The wrapper records the resulting weights hash and training-stream hash, including whether the latter matches the original Berkeley run. The replication compares interventions with contemporaneous baselines trained on identical within-seed streams. The same seed can produce small cross-platform differences in the generated stream and trained weights.
