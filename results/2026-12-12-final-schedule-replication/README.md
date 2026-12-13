# Independent schedule replication on ordinary forecasts

These comparisons use three Gated DeltaNet training conditions trained from scratch on personal A100 GPUs, at seeds 185, 186, 188. Each model saw 327.68 million training positions at length 512. Evaluation uses 2,048 paired series per cohort. The confirmation cohort uses seed 93093003 and was previously inspected for V2. Both trained schedules multiply writes on two of the four heads in each layer by min(1, 16/t). Trained coupling also multiplies log retention by this factor, whereas the no-fading arm sets retention to one on those heads. Test-time coupling applies the previously selected min(1, 1024/t) raised to the power 0.5 to writes and log retention on all heads.

At 65,536 observed transitions, each entry is the average of the seed-specific MSE ratios to a matched control. A ratio below one favors the schedule.

| Schedule | Matched seeds | New, comparison | V2, comparison | New, confirmation | V2, confirmation |
|---|---|---:|---:|---:|---:|
| Matched GDN | 185, 186, 188 | 1.000 | 1.000 | 1.000 | 1.000 |
| Test-time coupling | 185, 186, 188 | 0.782 | 0.779 | 0.774 | 0.782 |
| Trained coupling | 185, 186 | 0.238 | 0.243 | 0.251 | 0.256 |
| Trained write decay with no fading | 185, 186, 188 | 0.605 | 0.603 | 0.637 | 0.636 |

On the canonical cohort, trained coupling improved 64k MSE in 2/2 seeds, trained write decay with no fading in 3/3, and test-time coupling in 2/3. On the confirmation cohort, trained coupling improved 64k MSE in 2/2 seeds, trained write decay with no fading in 3/3, and test-time coupling in 2/3.

In V2, the test-time schedule used the original native checkpoints, whereas its trained schedule comparisons used retrained unscheduled baselines. In the replication, each seed uses a single freshly trained baseline for each intervention. Available arms share their initialization and training stream within each seed. The training-stream digest also matched the original Berkeley run in 1 of the 3 seeds (186). Repeating the same initialization seeds assesses reproducibility across runs and hardware. Each comparison counts distinct training seeds once. The coupled_train_s188 run produced no checkpoint. Its worker recorded `ValueError('Starting parameters differ from the archived experiment')`.

![Ordinary error by history. Faint lines show individual seeds.](ordinary.png)

The per-seed CSV contains the absolute errors and both ratios for every history. Run `python scripts/score_final_schedule_ordinary.py` from the repository to regenerate the two CSVs and figure from the released predictions.
