# Evidence Weighting and Long-History Generalization in Linear-Attention Forecasters

Alexander Tian, Avyukth Harish, Dhruv Hebbar, and Prarthan Ghosh · UC Berkeley CS 182/282

How much should a new observation change a forecast after a model has already seen thousands? On autoregressive series with a fixed, unknown coefficient, the Bayesian forecast gives an exact reference. At 512 observations the Gated DeltaNet and Transformer have similar error. At 65,536 observations Gated DeltaNet's error is nine times the Transformer's. Paired histories show that Gated DeltaNet gives new evidence too much influence on arrival and too little influence later.

**[Submitted-paper figures, tables, and source data](reproduce/submitted/README.md)** · **[Download model checkpoints](reproduce/submitted/CHECKPOINTS.md)** · [Compact reproduction download](https://github.com/Alex2262/project182/releases/tag/submitted-paper-2026-12-12)

## Reproduce the paper on CPU

From the repository root, with Python 3.11 or newer, run the following in a fresh environment.

```sh
python -m pip install -r reproduce/v2/requirements.txt
python reproduce_figures.py
python verify_results.py
```

The first command after installation rebuilds all five figures in PDF and PNG. The second regenerates the seven tables and checks the released data and scores. The outputs are in `outputs/submitted/`. Both commands run offline after installation. The [table notes](reproduce/submitted/TABLES.md) explain a 0.1 percentage-point difference in one printed entry.

[![Figure 1. Forecast error versus observed history for five recurrent architectures and a Transformer.](reproduce/submitted/figures/history.png)](reproduce/submitted/FIGURES.md)

The [experiment archive](results/README.md) includes earlier studies and later replications. The [training and checkpoint-loading guide](reproduce/v2/README.md) covers the GPU environment. The synthetic regression pilot and upstream harness are documented in the [original project setup](https://github.com/Alex2262/project182/blob/1c8300076d0039592337d1966e9935692bc2553a/README.md#earlier-regression-pilot).
