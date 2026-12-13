# Checkpoints for the submitted paper

The [asset index](checkpoint-files.tsv) lists the seed, download URL and SHA-256 for each model or auxiliary asset across the three project releases. The [submitted-paper guide](README.md) reproduces the figures and tables on CPU from the saved forecasts. Download weights when you want to run inference on new series.

| Paper result | Models to use |
| --- | --- |
| Fig. 1, architecture survey | In the [V2 release](https://github.com/Alex2262/project182/releases/tag/v2-paper-checkpoints), use `v2-survey-<architecture>-l{512,4096}-s{185,186}.pt`. The five architecture IDs are `delta-net`, `gated-deltanet`, `kda`, `gated-deltanet2` and `iso-kdn`. The Transformer comparison uses `v2-core-transformer-ctx<length>-s<seed>.pt`. The [follow-up release](https://github.com/Alex2262/project182/releases/tag/final-paper-replications-2026-12-12) also provides seed 187 for all ten recurrent configurations. |
| Fig. 2, Table 1, and the gradient conditions in Table 7 | The V2 core models have filenames beginning `v2-core-gdn-ctx` (length 512/1,024/2,048/4,096), `v2-core-gdn-adapt-` (full or keys and decay) and `v2-core-gdn-gradient-` (reset, detach or full backpropagation). GDN seeds are 185, 186 and 188. The Fig. 2 Transformer uses 185, 186 and 187. The core GDN has 128 value channels per head; the survey GDN has 64. |
| Fig. 3, Tables 2–3 and 6, native forecasts | Use the 512-trained core GDN and Transformer for their original two-seed packet and recency comparisons. Table 3’s Transformer reference adds seed 187. The packet data identify each checkpoint and cohort. Discounted least squares and Bayes have analytic forecasts. |
| Fig. 4, Fig. 5 (training loss) and schedule rows of Tables 3, 6 and 7 | Test-time schedules reuse the original `v2-core-gdn-ctx512-s{185,186,188}.pt` weights. The separately trained Berkeley models have different weights. Their original forecasts, logs and source hashes are available below. |
| Fig. 5, baseline validation | Original noisy-target GDN and Transformer, each trained at 512 on seeds 185/186. The [intermediate-checkpoint catalog](figure5-checkpoints.json) covers steps 625, 1,250 and 1,875. Step 2,500 is the corresponding V2 core checkpoint. [Saved forecasts](figure5-validation.npz) give the 128 series at all four steps. |
| Table 4 and Appendix D | `gate-correction-{B,D}-s{185,186}.pt` each requires the **same-seed core 512 GDN**, listed in the asset index. The fixed read addresses, probe predictions and ridge-fitting code are in `probe-fixed-addresses.pt` and `gate-corrections-and-probe-evidence.zip`. The original scorer saved the inputs and scores for refitting the ridge probes. Both five-address and matched token-only controller checkpoints are in `gdn-rich-*-l512-s{185,186}.pt`. |
| §4.1, external forecaster | Chronos-Bolt-mini was evaluated zero-shot. Its original script names the public model without recording a Hub revision. [Amazon weights](https://huggingface.co/amazon/chronos-bolt-mini) · [evaluation and results](chronos/). |
| §4.5, small write-counter study | The 2-layer, width-64 tests have seven public per-seed score files and a training script. The corresponding saved `base_s1/s2`, `evid_s1/s2`, `pos_s1/s2`, and `gate_s1` weights were unavailable. The frozen-counter runs use a separate 4-layer, width-128 model. [Scores, original scripts and CPU reproduction](toy/README.md). |

The [submitted-paper release](https://github.com/Alex2262/project182/releases/tag/submitted-paper-2026-12-12) includes three original width-128 toy baselines, from the same source commit as the scores. These files also remain available in the [original experiment directory](https://github.com/Alex2262/project182/tree/1ee9798bf923a0ab5d1e2b5392680d32fe2fd23e/experiments/lms_schedules_toy/checkpoints). For seeds 2–4 the stronger-history counter rises by 0.95%–2.45%. The archived seed 1 result is 4.05%, outside the paper’s rounded 1–3% description. The original seed 4 weights were unavailable.

| Frozen toy model | SHA-256 |
| --- | --- |
| [Seed 1](https://github.com/Alex2262/project182/releases/download/submitted-paper-2026-12-12/toy-frozen-counter-base-w128-s1.pt) | `fcb92997246672828a66f83a621c8a7a4ddcf7746838023a6939ea8b4aae6f7e` |
| [Seed 2](https://github.com/Alex2262/project182/releases/download/submitted-paper-2026-12-12/toy-frozen-counter-base-w128-s2.pt) | `34218ba2b19cd4bb69e189ec98e4ec4309258203b5e1a083d4b97e2e615fa683` |
| [Seed 3](https://github.com/Alex2262/project182/releases/download/submitted-paper-2026-12-12/toy-frozen-counter-base-w128-s3.pt) | `92bf5c943be799b434dffc84ff99b6f8f9b9be89781a35f76297de00a0fcc91e` |

## Download and verify one model

Run from the repository root. The inspector matches the downloaded file against the original V2 model catalog. Its default mode loads and inspects weights on CPU. The V2 reproduction guide gives dependencies, including Python 3.11 or newer and PyTorch, and CUDA inference commands.

```sh
gh release download v2-paper-checkpoints -R Alex2262/project182 \
  -p 'v2-core-gdn-ctx512-s185.pt' -D weights
python reproduce/v2/checkpoint.py weights/v2-core-gdn-ctx512-s185.pt
```

To inspect the intermediate GDN at step 625, run from the repository root. The other intermediate files use the same loader.

```sh
gh release download submitted-paper-2026-12-12 -R Alex2262/project182 \
  -p 'fig5-gdn-l512-step625-s185.pt' -D weights
python reproduce/v2/checkpoint.py weights/fig5-gdn-l512-step625-s185.pt \
  --catalog reproduce/submitted/figure5-checkpoints.json
python reproduce/submitted/verify_figure5.py
```

The two earlier machine-readable release manifests also give file sizes, source-run identities and settings. The eight scheduled models in the follow-up release were trained independently on A100s. That release includes ten additional seed-187 survey models and a step-zero seed-188 initialization with provenance. [V2 manifest](https://github.com/Alex2262/project182/releases/download/v2-paper-checkpoints/checkpoint-index.json) · [follow-up manifest](https://github.com/Alex2262/project182/releases/download/final-paper-replications-2026-12-12/replication-index.json) · [V2 inference guide](../v2/README.md).

## Historical Berkeley weights

The [original run directory](../../results/2026-12-07-decay-ablations-full-scale/) contains training manifests, learning curves and stationary and shift predictions. The [15 packet prediction archives](../../results/2026-12-12-packets-berkeley-checkpoints/raw/) support every row of the submitted schedule packet comparison, including trained-coupled seed 188. The separately trained Berkeley weight files remain unavailable for download. Only their custodians can supply the originals. The source hashes distinguish them from the independent A100 replications.

For a custodian with the original directory, the [checksum list](berkeley-original-sha256.txt) gives the 18 required paths and original hashes: six training arms (`base`, `split`, `alpha1_only`, `rls`, `coupled_train`, and `learned2`) for seeds 185, 186 and 188. From the directory that contains the `train/` subtree, the commands below verify exactly those files and package them for transfer. Set `checksum_list` to the absolute path of the downloaded list.

```sh
sha256sum -c "$checksum_list" &&
  awk '{print $2}' "$checksum_list" | tar -cf berkeley-original-weights.tar -T -
```
