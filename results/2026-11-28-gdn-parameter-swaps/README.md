# AR(1) within-seed parameter swaps

Cross original/adapted all-layer key projections with original/learned shared log-decay scalar from jointly adapted checkpoints. Three seeds, 2048 fresh series (93080003), full and latest512 inference at identical queries. Every other parameter is checked against the original checkpoint; every prediction starts from fresh state. No optimization. Shading is the range over seeds, not a confidence interval. These rollbacks test dependence of a jointly learned solution on each component; independently trained K-only controls answer a different question.
