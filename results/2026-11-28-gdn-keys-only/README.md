# Matched K-only controls

Three seeds 185/186/188; all-layer key projections only. Same 16k context, 1000-step schedule, 131.072M additional positions, parent checkpoints and data hashes as K plus scalar. New controls and scalar runs use personal A100 80GB; historical K+a_proj/full controls used H100. No claim of hardware-invariant small differences. Evaluation cohort is shared and repeatedly inspected. Transformer uses seeds185/186/187; separately trained 4k GDN uses185/186/188. The separately trained baselines have different total training budgets.

64k mean errors:
{
  "original": 0.0004379680937305831,
  "keys": 0.00014685061414705915,
  "scalar": 8.578592603775863e-05,
  "key_alpha": 7.634976707447662e-05,
  "full": 7.729014397952588e-05,
  "gdn4k": 0.00011081900818233817,
  "transformer": 4.0296401525742656e-05
}
