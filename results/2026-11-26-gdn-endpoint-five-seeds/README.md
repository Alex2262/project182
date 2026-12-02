# Five-seed GDN endpoint replication

Seeds 185, 186, 188, 189, 190 at training contexts 512 and 4096. New seeds use the same optimizer, model, schedule, positions per step and total position budget as the earlier two-seed sweep. Batch 256 at 512 and batch 32 at 4096, each with four accumulation steps; this changes the number of independent series, not the position budget.

The new six runs are in raw/. Earlier source paths are in summary.json. The main endpoint_history figure shows seed ranges, not confidence intervals. Training curves show every seed. Evaluation uses the repeatedly inspected 512-series validation cohort; the separate state-probe study uses new disjoint fitting, tuning and test series.
