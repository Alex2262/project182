# Expanded architecture survey and independent schedule replication

The [submitted-paper guide](../submitted/README.md) identifies the figures and tables as printed. This directory also includes the later survey seed and independent schedule runs.

From the repository root, run the following on a CPU with Python 3.11 or later.

```sh
python -m pip install -r reproduce/v2/requirements.txt
python reproduce/final/reproduce.py --output final-outputs
```

The command writes the five figures as PNG and PDF, regenerates the tables, and reports the numerical checks in `final-outputs/verification.json`. With `--verify-only`, the command saves just the verification and headline metrics. Use `--from-branches` to reconstruct the packet differences from the original branch forecasts and verify the [source file digests](source_files.json). [inputs.json](inputs.json) identifies and fingerprints every input. Files identical to the [original V2 release](../v2/README.md) are read from that directory. Both analyses can be reproduced from the same checkout.

## The evidence behind the figures

| Figure | Evidence and comparison |
| --- | --- |
| [History](figures/history.png) | Ordinary forecast error on the same 2,048 series at each history length. The figure combines all 30 recurrent survey checkpoints, five architectures at two training lengths with seeds 185, 186 and 187. The 512-trained Transformer has three seeds and the 4,096-trained Transformer has two. The same five canonical reference arrays determine ordinary forecast error. [Per-checkpoint scores and receipts](../../results/2026-12-12-ar1-mixer-seed187/) |
| [Packet](figures/packet.png) | The same prefix branches into two 512-transition packets with a common endpoint. The forecast difference at arrival measures the initial response. The same difference after an identical 8,192-transition continuation measures persistence. The verifier recomputes the three-seed response curves, same-length evidence-strength comparisons and paired bootstrap intervals. [Per-series forecast differences and source hashes](data/packet_revision/) |
| [Capacity](figures/capacity.png) | Restricted and full adaptation of the GDN, with training context and seed held fixed within each comparison. The adaptation panel uses its own cohort. [Recorded adaptation scores](../v2/data/adaptation_context.csv) |
| [Schedules](figures/schedules.png) | The left panel shows stationary forecast error. The right panel measures tracking after the coefficient changes. The release inventory identifies the original full-scale schedule-training files still awaiting recovery. [Full-scale schedule records](../v2/data/decay_full_scale/) |
| [Learning](figures/learning.png) | Per-run training and validation measurements. [Validation curves](../v2/data/validation_curves.json) |

This expanded analysis includes a separate paired replication of the schedule packet experiment. The four conditions were the reference GDN, a coupled schedule applied at inference to those weights, a model trained with the coupled schedule, and a model trained with write decay and no fading. The independent replication's [matched score table](../../results/2026-12-12-final-schedule-packets/matched_grid_metrics.csv) uses the same completed training seeds for every policy. The current matched grid contains seeds 185 and 186 (eight policy/seed evaluations). The [full score table](../../results/2026-12-12-final-schedule-packets/packet_metrics.csv) also includes the seed-188 baseline, test-time coupled and trained write-decay evaluations, for eleven verified policy/seed evaluations. Each [ordinary per-series source](../../results/2026-12-12-final-schedule-replication/ordinary_predictions.npz) is separate from the counterfactual packet data. The [plot](../../results/2026-12-12-final-schedule-packets/packet_comparison.png) shows packet gain at arrival and 8k later alongside the Bayesian reference.

The [appendix probe inputs](data/appendix_evidence/) contain head-level predictions, address draws and optimizer-pilot records. For packet and training-seed comparisons the independent replication unit is the trained checkpoint. Bootstrap intervals over series quantify variation for a fixed checkpoint.

## Weights and training

The [V2 checkpoint guide](../v2/README.md) covers the original forecasters, matched-head survey, frozen gate corrections and local CUDA runtime. The [final replication release guide](https://github.com/Alex2262/project182/releases/download/final-paper-replications-2026-12-12/RELEASE-GUIDE.md) provides separate loading instructions for the later schedule checkpoints and survey seed. Use the schedule stored with a trained checkpoint when reconstructing its forward pass.

To rescore the 30 frozen survey archives, including the paired bootstrap comparisons, run from the repository root:

```sh
python scripts/export_ar1_mixer_survey.py --out ./survey-rescored
```

To list the third-seed survey training configurations, or retrain one on a local GPU in the documented CUDA environment:

```sh
python reproduce/final/train_survey_replication.py
python reproduce/final/train_survey_replication.py --run alex_261212_ar1_mixer_seed187_delta_net_l512_s187 --output ./delta-replication
```
