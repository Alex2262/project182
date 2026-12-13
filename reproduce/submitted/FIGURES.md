# Figures in the submitted report

The five PDFs and PNG previews below are generated from the released measurements. Run the plotting script from the repository root with NumPy and Matplotlib installed.

```sh
python reproduce/v2/reproduce_figures.py --output build/submitted-figures
```

| Paper | Figure | Inputs under [reproduce/v2/data](../v2/data) |
|---|---|---|
| Fig. 1, p. 4 | [Forecasting error versus history](figures/history.pdf) · [PNG](figures/history.png) | `survey.csv`. The submitted architecture comparison uses the original two-seed survey at training lengths 512 and 4,096. |
| Fig. 2, p. 5 | [Training length and fine-tuning](figures/capacity.pdf) · [PNG](figures/capacity.png) | Left: `gradient.csv` and `ordinary_reference.npz`. Right: `adaptation.json` and `adaptation_reference.npz`. Each panel uses the Bayesian reference for its own evaluation cohort. |
| Fig. 3, p. 6 | [Response to new evidence](figures/packet.pdf) · [PNG](figures/packet.png) | `packet.csv` for the 8,192-step prefix and four readout delays. `precision_packet_scores.csv` for the weak/strong evidence comparison at fixed length. The figure uses seeds 185 and 186. |
| Fig. 4, p. 7 | [Stationary and changing coefficients](figures/schedules.pdf) · [PNG](figures/schedules.png) | `decay_full_scale/metrics.csv`, `decay_full_scale/summary.json` and `decay_full_scale/shift_s{185,186,188}/shift.json`. These are the original full-scale schedule runs. |
| Fig. 5, p. 15 | [Training and validation curves](figures/learning.pdf) · [PNG](figures/learning.png) | Left: `decay_full_scale/training/{base,coupled_train}_s{185,186,188}.json` for noisy-target training loss. Right: [per-series predictions](figure5-validation.npz) and `validation_curves.json` for native GDN and Transformer 64k errors on 128 series. [Check all 16 points](verify_figure5.py) or [download the corresponding weights](CHECKPOINTS.md). |

## Verification

All five regenerated PDF drawing streams and their marker streams match the corresponding embedded figures in the submitted manuscript. The [manifest](figure_manifest.json) records the submission fingerprint, chart fingerprints, and plotting versions. The optional checker ignores PDF creation dates and container metadata. The commands below require PyMuPDF in addition to the plotting dependencies.

```sh
python -m pip install pymupdf
python reproduce/submitted/verify_figures.py --output build/submitted-figures

# Also check the embedded figures if you have the submitted manuscript.
python reproduce/submitted/verify_figures.py --output build/submitted-figures --paper "/path/to/submitted.pdf"
```

For regenerated PDFs whose drawing commands differ, the checker also accepts an identical rendering at 144 dpi. Other Matplotlib or font versions may change the layout slightly. To reproduce the checked appearance, use the versions in the manifest.
