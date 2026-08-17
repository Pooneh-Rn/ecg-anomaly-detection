# ECG Anomaly Detection with an Autoencoder

Detecting abnormal heartbeats from the ECG5000 dataset using autoencoders trained only on
normal beats. Built as part of an Advanced Data Mining course project (Spring 2026) — compares a
convolutional autoencoder against an LSTM autoencoder, with a validation-set-driven anomaly
threshold instead of an arbitrary cutoff.

## Summary

- **Input**: 140-length heartbeat sequences (ECG5000), 2,919 normal / 2,079 abnormal.
- **Approach**: train an autoencoder on normal beats only; high reconstruction error on unseen
  data flags an anomaly.
- **Original contribution**: (1) compare a convolutional autoencoder against an LSTM autoencoder
  (matched 16-dim bottleneck), and (2) pick the anomaly threshold by maximizing F1 on a held-out
  labeled validation set, instead of an arbitrary percentile cutoff.

| Model | Threshold | Precision | Recall | F1 |
|---|---|---|---|---|
| ConvAE | 0.01721 | 0.978 | 0.987 | **0.982** |
| LSTMAE | 0.04036 | 0.960 | 0.950 | 0.955 |

ConvAE clearly outperformed LSTMAE. The reconstruction-error distributions show why: ConvAE
separates normal vs. abnormal error with almost no overlap, while LSTMAE's distributions overlap
more. Looking at example reconstructions, the LSTM decoder's output goes flat partway through
the sequence (loses positional tracking on a repeated, static bottleneck input), while the
convolutional decoder tracks the full waveform shape throughout. Full writeup, including the
discussion of the "too-good autoencoder" paradox, is in [`report.md`](./report.md).

## Running it

Self-contained, runs top to bottom in Google Colab with a GPU runtime. Downloads ECG5000
automatically from a public CSV mirror — no manual data setup needed.

1. Open `notebook.ipynb` in Colab.
2. Set **Runtime > Change runtime type > GPU**.
3. **Runtime > Run all**.


## Dependencies

Installed automatically by the first cell: `torch`, `pandas`, `numpy`, `matplotlib`,
`scikit-learn`. No local setup needed if running in Colab.

## Reproducibility

Random seed fixed at 42 throughout. Both autoencoders are trained exclusively on normal beats;
the labeled validation and test sets (used for threshold selection and final evaluation
respectively) are never used during training.
