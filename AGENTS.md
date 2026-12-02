# AR(1) model comparisons

Use `config/evaluation/ar1_comparison_v1.json` for new AR(1) checkpoint comparisons unless the user explicitly requests a different cohort. It fixes 2,048 series, seed 93090003, the sampler, distribution, reference-array hashes, and history lengths 512 through 65,536.

Generate each complete series once and evaluate nested prefixes; every model must receive identical observations and query positions at each history length. Verify reference arrays against the protocol before combining results. Reevaluate historical checkpoints on this cohort rather than silently mixing evaluation sets. Retain historical artifacts as provenance.

This cohort is repeatedly inspected validation data. Reserve a separate untouched cohort for final confirmation. Changing the series count or sampler can change the generated series even when the seed stays fixed.
