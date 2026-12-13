# Native packet baselines for the schedule replication

These numbers come from frozen predictions for seeds 185, 186, and 187 on the same 2,048 validation series. The last column uses the unit-strength Bayesian response as its projection direction, as in the five-strength experiment.

| Forecaster | Long/short arrival response | Arrival gain after 8k | Gain another 8k later | Response reduction with stronger prior |
|---|---:|---:|---:|---:|
| GDN | 0.917 | 10.354 | −0.013 | 2.86% |
| Transformer | 0.119 | 0.999 | 0.996 | 42.35% |
| Bayes | 0.118 | 1.000 | 1.000 | 50.70% |

Each natural packet contains 512 transitions. The two possible packets share endpoints and all later observations. The long/short ratio compares the aligned forecast change at arrival after 8,192 versus 512 previous transitions. At a given delay, gain 1 matches the Bayesian forecast change along the Bayesian direction. The per-series normalized squared response error measures discrepancies a mean gain can conceal. For the strong/weak test, prior length stays fixed at 8,192 and the two histories agree on the posterior coefficient mean and their latest 512 transitions.

[Per-seed measurements and 95% intervals](packet_metrics.csv) include both the published weak-direction and five-strength unit-direction definitions. The bootstrap resamples complete validation series, paired across conditions, and conditions on the observed seeds. The historical two-seed GDN long/short ratio was 0.888. Including seed 187 raises it to 0.917. The archived baseline uses seeds 185, 186, and 187, while the full-scale schedule experiment uses 185, 186, and 188. Compare interventions with their own matched-seed baseline.

From the repository root, run `python scripts/score_final_schedule_packets.py`. The script verifies packet reference provenance, matches checkpoint digests across the archived natural and strength evaluations, and writes the table. New schedule predictions go in `raw/`. Supply `--replication-manifests <directory>` for independent training replications. Their paired comparisons use the base checkpoint from the same experiment and seed.

### Reproducing the schedule comparison

Generate the inputs with `python scripts/prepare_final_schedule_packets.py --out /tmp/final-packet-inputs`. This verifies the published row ordering, every natural packet and both endpoint strength manipulations. To reuse the existing five-strength inputs, add `--strength-cache <directory>`.

The independent replication trains three arms for each of seeds 185, 186, and 188. Its unscheduled GDN supplies two evaluation policies. In the first it runs normally. In the second it scales beta and log-alpha on all heads by `min(1, 1024/t)^0.5`. The other two arms train with a schedule on heads 0 and 1 of each layer, using `min(1, 16/t)` to scale beta. The coupled arm scales log-alpha by the same factor. The no-fading arm sets alpha to one on those heads from the first observation. Each policy uses the same precomputed log-alpha kernel path. This distinction matters when comparing these policies with the archived native implementation.

The frozen evaluator takes one checkpoint, its training manifest, and the desired evaluation policy. For example:

```sh
python scripts/eval_final_schedule_packets.py --arm test_coupled --seed 185 \
  --weights base_s185/last.pt --replication-manifest base_s185/replication_manifest.json \
  --inputs /tmp/final-packet-inputs --out base_s185/packet/test_coupled
```

Use the same checkpoint with `--arm base` to get its matched unscheduled result. Use the corresponding training checkpoint with `--arm coupled_train` or `--arm rls` for each trained schedule. Once the training output directories are together, score them with `python scripts/score_final_schedule_packets.py --raw <replication-batch-directory> --replication-manifests <replication-batch-directory>`. The source and seed columns of the CSV distinguish the archived models and the independent replication.
