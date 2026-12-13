# Schedule packet tests on the original Berkeley checkpoints (seeds 185, 186, 188)

**Question.** Do the Section 3.4 schedules repair the packet failures of Section 3.3?

**Why this run.** The [replication packet test](../2026-12-12-final-schedule-packets/README.md) has no trained-coupled model for seed 188, because that retraining run stopped at its starting-parameter check. The original seed-188 coupled checkpoint exists, so this run scores every condition on the original checkpoints. These are the same trained models as the [full-scale schedule study](../2026-12-07-decay-ablations-full-scale/README.md). Nothing was retrained, and no results are pooled with the replication.

## Results (mean of three seeds)

| Forecaster | Long/short response | Arrival gain | Gain 8k later | Reduction under stronger evidence |
|---|---:|---:|---:|---:|
| Original GDN | 0.902 | 10.26 | 0.009 | 3.3% |
| Retrained GDN, no schedule | 0.902 | 10.25 | 0.008 | 3.2% |
| Coupled at test time | 0.450 | 5.11 | 0.151 | 12.5% |
| Trained write decay, no fading | 0.422 | 3.95 | 0.649 | 15.9% |
| **Trained coupled** | **0.311** | **2.91** | **0.827** | **25.5%** |
| Transformer (archived, seeds 185/186/187) | 0.119 | 1.00 | 0.996 | 42.3% |
| Bayes | 0.118 | 1.00 | 1.000 | 50.7% |

Closer to the Bayes row is better. Definitions are those of the replication README.

Per seed (185 / 186 / 188):

| Forecaster | Arrival gain | Gain 8k later | Reduction under stronger evidence |
|---|---|---|---|
| Retrained GDN, no schedule | 8.90 / 11.13 / 10.73 | 0.071 / -0.044 / -0.004 | 5.5% / 1.8% / 2.4% |
| Coupled at test time | 4.31 / 5.52 / 5.50 | 0.220 / 0.088 / 0.144 | 13.0% / 11.4% / 13.1% |
| Trained write decay, no fading | 4.76 / 3.56 / 3.55 | 0.525 / 0.712 / 0.710 | 17.8% / 12.8% / 17.0% |
| Trained coupled | 3.24 / 2.50 / 3.01 | 0.731 / 0.871 / 0.878 | 24.1% / 25.1% / 27.3% |

## Reading

- **The schedules repair the failures partly, not fully.** Every schedule moves all four measures toward Bayes in every seed. Trained coupled is closest on all four in every seed.
- **Trained coupled** still reacts about 2.9 times too strongly on arrival, and makes about half the Bayesian reduction under stronger evidence.
- **Per-series errors stay large.** Normalized squared response error on arrival falls from 116 to 18 for trained coupled, but ignoring the packet scores 1. At 8k later it is 1.85, also above 1. A gain near one describes the average scale, not accuracy on individual series.
- **It agrees with the replication**, where trained coupled scored 0.307 / 2.88 / 0.825 / 24.1% on seeds 185 and 186.

## Protocol

- Inputs, evaluator and scorer are the released ones, unmodified. The prepared inputs passed all published hash checks, and the evaluator verified each checkpoint's SHA-256.
- The two trained schedules are compared with the retrained GDN. Test-time coupling runs on the original checkpoints, so it is compared with the original GDN.
- `packet_metrics.csv` has per-seed values, paired differences and 95% intervals. The intervals resample series and treat the trained models as fixed.
- 2,048 series, batch 32, chunk 4,096, RTX A4500 and RTX 4500 Ada GPUs (Slurm 71746-71760), 2-6 minutes per run.

```sh
sbatch scripts/final_schedule_packets_prep.sbatch <input-dir>
sbatch scripts/final_schedule_packets.sbatch <arm> <seed> <weights> <input-dir> results/2026-12-12-packets-berkeley-checkpoints/raw
python scripts/score_final_schedule_packets.py --out results/2026-12-12-packets-berkeley-checkpoints
```

`schedule_packets_table.tex` is the table for the paper.
