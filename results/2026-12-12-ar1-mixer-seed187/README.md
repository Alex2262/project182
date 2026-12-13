# AR(1) mixer survey

30 recurrent checkpoints, each evaluated on the same 2,048 validation series. Each checkpoint trained for 2,500 updates and 327.68M transitions. Within each seed and training length all five architectures consumed the same training data in the same order.

MSE at 64k is the mean squared difference from the true conditional mean over 2,048 series. The Bayesian forecast scored 3.81407e-06 on these histories. Packet error is the sum of squared errors in the alternative-minus-original response divided by the sum of squared Bayesian responses. Weak and strong priors each receive half the weight. Bayes scores zero and ignoring both packets scores one.

| Architecture | Training length | Seed | MSE at 64k | Arrival packet error | Packet error 8k later |
|---|---:|---:|---:|---:|---:|
| delta_net | 512 | 185 | 0.012818 | 100.2 | 2.881 |
| delta_net | 512 | 186 | 0.01646 | 83.41 | 3.593 |
| delta_net | 512 | 187 | 0.020487 | 99.84 | 2.756 |
| delta_net | 4,096 | 185 | 0.0014746 | 18.55 | 2.346 |
| delta_net | 4,096 | 186 | 0.00093379 | 15.47 | 2.269 |
| delta_net | 4,096 | 187 | 0.00087456 | 19.43 | 2.09 |
| gated_deltanet | 512 | 185 | 0.00043426 | 171.6 | 2.859 |
| gated_deltanet | 512 | 186 | 0.00036045 | 143.9 | 2.183 |
| gated_deltanet | 512 | 187 | 0.00032242 | 120.9 | 2.153 |
| gated_deltanet | 4,096 | 185 | 0.00010967 | 30.83 | 2.499 |
| gated_deltanet | 4,096 | 186 | 0.00011161 | 26.47 | 1.713 |
| gated_deltanet | 4,096 | 187 | 0.0001545 | 23.84 | 1.712 |
| kda | 512 | 185 | 0.00042469 | 171.3 | 2.736 |
| kda | 512 | 186 | 0.00040166 | 168.4 | 1.992 |
| kda | 512 | 187 | 0.00040277 | 127.7 | 1.874 |
| kda | 4,096 | 185 | 0.0001193 | 32.21 | 2.339 |
| kda | 4,096 | 186 | 0.00012273 | 34.33 | 1.863 |
| kda | 4,096 | 187 | 0.00011035 | 22.73 | 1.944 |
| gated_deltanet2 | 512 | 185 | 0.00043617 | 177.5 | 2.725 |
| gated_deltanet2 | 512 | 186 | 0.00039272 | 135.6 | 1.782 |
| gated_deltanet2 | 512 | 187 | 0.00024296 | 87.39 | 1.868 |
| gated_deltanet2 | 4,096 | 185 | 0.00012775 | 38.26 | 2.073 |
| gated_deltanet2 | 4,096 | 186 | 9.1821e-05 | 24.16 | 1.592 |
| gated_deltanet2 | 4,096 | 187 | 0.00010236 | 22.95 | 1.675 |
| iso_kdn | 512 | 185 | 0.00039808 | 189.6 | 2.031 |
| iso_kdn | 512 | 186 | 0.00039759 | 200.4 | 3.093 |
| iso_kdn | 512 | 187 | 0.00051158 | 235.5 | 3.2 |
| iso_kdn | 4,096 | 185 | 0.0001813 | 84.43 | 1.839 |
| iso_kdn | 4,096 | 186 | 0.00018543 | 83.81 | 2.976 |
| iso_kdn | 4,096 | 187 | 0.00026405 | 94.37 | 3.065 |

The [per-checkpoint scores](scores.csv) use 2,000 whole-series bootstrap draws. The [paired comparisons](paired_comparisons.csv) reuse those same draws across architectures, histories, branches, strengths and training lengths. Intervals condition on each trained model. The [ordinary comparators](ordinary_baselines.csv) include Bayes and every verified Transformer endpoint at the indicated seeds. The 4,096-trained Transformer has archived scores for 185 and 186.

[Checkpoint summary](checkpoint_summary.csv) · [Receipts and hashes](verification.json)
