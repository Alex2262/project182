# Five-seed GDN context sweep

All 20 fixed-recipe models: training histories 512, 1024, 2048, 4096 and seeds 185, 186, 188, 189, 190. Each sees 327.68M positions in 2500 optimizer steps; sequence batches decrease with length while positions per step stay fixed.

The six new 1k/2k runs for seeds 188–190 are in raw/. Earlier results are referenced in summary.json. The history plot uses full-history predictions; metrics.csv also contains latest-512 replay. The last panel averages five seeds; shading is their range, not a confidence interval. All evaluations use the same repeatedly inspected validation cohort, seed 920000000.

These are native GDN predictions. The new six checkpoints have not yet undergone state probing; do not combine this cohort with the separate probe test cohort. No model architecture, optimizer, or probe method was changed.
