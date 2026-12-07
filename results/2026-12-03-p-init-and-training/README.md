# p initialization and training length (2026-12-03)

This is a follow-up to the [local beta-decay pilot](../2026-12-02-local-beta-decay-pilot/README.md). The tables and takeaways are in that README, under "Follow-up". A plain-language summary of the whole study is in [`SUMMARY.md`](../2026-12-02-local-beta-decay-pilot/SUMMARY.md).

Runner: `scripts/run_p_init_and_training.sh`, which calls `scripts/local_beta_decay_pilot.py`.

| Folder | Training | Arms | Log |
|---|---|---|---|
| `len128/` | 128-step histories, batch 64 | rls, learned2, learned1 | `len128.log` |
| `len512/` | 512-step histories, batch 16 | base, learned2, learned05, learned1 | `len512.log` |

Each folder has `results.json` with the config, per-history MSE, gates, and `p_trajectory` (p every 100 steps). It also has per-run predictions (`<arm>_s<seed>_pred.npy`). Checkpoints (`*.pt`) stay local and are not in Git.

The 128-step `base`, `learned`, and `learned05` arms used for comparison come from the pilot folder. Both use the same seeds and training data.

Evaluation set: dev cohort with seed 777001, 512 series, length 4096. This is not the canonical `ar1_comparison_v1` cohort.
