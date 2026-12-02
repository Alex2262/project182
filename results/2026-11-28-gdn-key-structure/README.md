# Existing-checkpoint key structure and evidence-response diagnostics

Three inference-only personal A100-80GB workers, seeds 185/186/188. Original fixed-512 models plus existing K+a_proj adaptations at 4k/8k/16k (1,000 steps and equal 131.072M added positions). All variants use 512 fresh paired series, seed 93060003, evaluation histories 512 through 64k. No parameters are optimized or selected using these data. Full and latest512 predictions end at the same query; suffix Bayesian reference accounts for the first visible observation. Quadrature convergence checked.

Evidence response compares full-minus-suffix model changes with full-minus-suffix Bayes changes. A slope of one only establishes average scale; normalized response error and actual forecast MSE must be inspected as well. Full and suffix errors may cancel in their difference. These are end-to-end behavioral diagnostics, not unique localization of a mechanism. Conditional-prefix resampling is not part of this batch.

For each layer within a seed, approximate the 4k/8k weight delta by its scalar projection onto the 16k delta; report coefficient and residual norm and evaluate the replacement with the corresponding a_proj unchanged. The projection fits weights, not forecast labels. Shared-input normalized key measurements use four fresh original-model streams of length16k, including frozen convolution and activation. They isolate projection changes on fixed inputs, not changed upstream features. Keys or heads are not aligned across independent seeds.

Rank1/4/16 conditions truncate the SVD of each existing key delta and preserve corresponding adapted a_proj. This tests post-hoc compressibility, not whether low-rank training can discover a repair. Low-rank variants change all four key projections together. Float64 SVD reconstruction checked; all checkpoint hashes and inference parameter hashes verified. Resulting predictions and source snapshots are released.

## Findings

On the fresh 512-series cohort, the mean 64k MSE is 4.1166e-4 before adaptation and 1.2026e-4, 9.8297e-5, and 8.5705e-5 after 4k, 8k, and 16k K+a_proj adaptation. The mean normalized error in the full-minus-suffix response falls from 0.6305 to 0.2228 after 16k adaptation. The response slope increases in every seed, from 0.32–0.48 to 0.72–0.81. This combines better Bayesian response alignment with better actual forecasting; it supports more useful history use but does not uniquely identify its internal mechanism.

The coefficient along the 16k key-update direction increases from 4k to 8k to 16k in all 12 layer/seed combinations. The 16k endpoint is one by construction. This direction explains 64–86% of the squared norm of 4k updates and 85–95% of 8k updates. The direction is estimated separately within each parent seed; it is not a universal direction shared across models, and it uses the already trained 16k checkpoint.

For the 16k adaptation, mean 64k MSE after rank1/4/16 truncation is 2.7227e-4 / 1.3422e-4 / 8.8991e-5, versus 8.5705e-5 with the full key update. Rank16 preserves approximately 99% of the mean MSE reduction relative to the original model. This is post-hoc compression of a learned update, not evidence that rank16 training will find the same update. Individual seeds remain visible in the plots.

The shared_key_shift plot shows normalized key changes after the frozen convolution and activation on identical original-model layer inputs. The mean angular change increases with adaptation history in all 12 layer/seed combinations on these four traced series. This small diagnostic cohort measures functional changes but does not establish their generality over all series.

At the same 64k query, the suffix-only Bayes reference has MSE 5.3144e-4, while the full-history Bayes reference has MSE 3.6725e-6. The original full-history GDN averages 4.1166e-4; the 16k-adapted GDN averages 8.5705e-5. Performance substantially below the suffix Bayesian reference supports use of information beyond the final 512 transitions on this fresh cohort. The remaining gap to full-history Bayes is still large.
