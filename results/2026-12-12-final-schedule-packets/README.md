# Do recurrent update schedules repair the packet response?

The four policies below share training seeds 185, 186 and the same 2,048 validation series. The coupled-at-inference condition reuses the exact unscheduled checkpoint for each seed. The other two conditions were trained from scratch with the indicated schedule. All GDNs have four layers, width 256, and a 512-transition training context.

| Forecaster | Training seeds | Long/short response | Arrival gain | Gain 8k later | Reduction under stronger evidence |
|---|---|---:|---:|---:|---:|
| Unscheduled GDN | 185,186 | 0.889 | 10.05 | 0.005 | 3.5% |
| Coupled at inference | 185,186 | 0.432 | 4.88 | 0.148 | 12.5% |
| Trained coupled | 185,186 | 0.307 | 2.88 | 0.825 | 24.1% |
| Trained write decay, no fading | 185,186 | 0.438 | 4.11 | 0.572 | 15.9% |
| Transformer, archived | 185,186,187 | 0.119 | 1.00 | 0.996 | 42.3% |
| Bayes | Analytic | 0.118 | 1.00 | 1.000 | 50.7% |

Long/short compares signed forecast movement at packet arrival after 8,192 versus 512 previous transitions. Arrival and delayed gains project the model’s response on the Bayesian response after the long history. A gain of one matches its average signed scale. The last column compares two 8k histories with matched posterior means and different regressor energy. Both use the unit-strength Bayesian response as their projection direction.

The paired 95% intervals resample the same 2,048 series across histories, delays, models and seeds. They quantify uncertainty from the validation series conditional on these trained models. The CSV also reports normalized squared response error for individual series.

## Coverage and reproduction

The [common-seed scores](matched_grid_metrics.csv) retain a complete four-policy comparison. The [all-available scores](packet_metrics.csv) give each condition’s verified seeds and include paired differences with the matched unscheduled checkpoint. Additional verified seed results are listed below.

| Additional forecaster | Seed | Long/short response | Arrival gain | Gain 8k later | Reduction under stronger evidence |
|---|---|---:|---:|---:|---:|
| Unscheduled GDN | 188 | 0.940 | 10.81 | -0.058 | 2.0% |
| Coupled at inference | 188 | 0.483 | 5.55 | 0.108 | 14.1% |
| Trained write decay, no fading | 188 | 0.382 | 3.55 | 0.729 | 17.1% |

From the repository root, run:

```sh
python scripts/score_final_schedule_packets.py --replication-manifests results/2026-12-12-final-schedule-packets/training_manifests
python scripts/score_final_schedule_packets.py --replication-manifests results/2026-12-12-final-schedule-packets/training_manifests --matched-seeds 185 186
python scripts/plot_final_schedule_packets.py
```

[Protocol and training conditions](NATIVE_BASELINES.md) · [Comparison figure](packet_comparison.pdf) · [Paired predictions](raw/) · [Immutable training manifests](training_manifests/)
