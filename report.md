# AE-1: ECG Anomaly Detection with an Autoencoder

## 1. Problem & Data

The task is to detect abnormal heartbeats using reconstruction error from an autoencoder trained
only on normal beats. I used ECG5000, which has 4,998 heartbeat sequences of length 140 (2,919
normal, 2,079 abnormal) — so already a meaningfully imbalanced dataset, which matters for how I
evaluated things later.

The core idea behind reconstruction-based anomaly detection is simple: if you train an
autoencoder exclusively on normal data, it should get good at reconstructing normal patterns and
comparatively bad at reconstructing patterns it has never seen. High reconstruction error then
becomes a proxy for "this doesn't look like what I was trained on." I split normal beats into
train/val/test (2043/437/439) and abnormal beats into val/test only (1039/1040) — the model never
sees a single abnormal beat during training, which is the whole point.

## 2. Method

I trained two autoencoder architectures with a matched latent bottleneck size (16 dimensions in
both cases, so neither model gets an unfair capacity advantage from a larger latent space):

- **ConvAE**: a 1D convolutional encoder/decoder that downsamples the 140-length sequence through
  two strided conv layers, then mirrors back up with transposed convolutions.
- **LSTMAE**: an encoder LSTM that compresses the sequence into a bottleneck vector, and a decoder
  LSTM that reconstructs the sequence from a repeated copy of that vector at every timestep.

Both were trained with MSE reconstruction loss on normal beats only, with early stopping based on
validation loss (though in practice, both models used most or all of the 100-epoch budget before
plateauing — ConvAE's best epoch was 100, LSTMAE's was 95, so neither triggered early stopping in
the strict sense, they just kept slowly improving for a long time).

## 3. Original Contribution

I went with two angles here rather than one, since they turned out to complement each other well.

**Architecture comparison.** My hypothesis was that a convolutional autoencoder — which processes
local waveform shape through its receptive field — would separate normal and abnormal
reconstruction error more cleanly than an LSTM autoencoder, since ECG abnormalities (like a
malformed QRS complex) tend to show up as local shape distortions rather than long-range
sequential dependencies.

**Justified thresholding.** Rather than picking an arbitrary percentile cutoff on reconstruction
error (which is what a lot of tutorial-level anomaly detection code does), I held out a labeled
validation set (normal + abnormal beats, never touched during training) and swept thresholds to
find the one that maximizes F1 on that set. That threshold is then frozen and evaluated on a
separate, held-out test set — so the threshold choice is data-driven and doesn't peek at the test
set.

## 4. Experiments

Both autoencoders trained on the same 2043 normal training beats, same seed, same optimizer
(Adam), for up to 100 epochs with the best-validation-loss checkpoint reloaded before evaluation.
Threshold selection used precision-recall sweeps on the labeled validation set (normal_val +
abnormal_val = 1476 beats), and final evaluation used the held-out test set (normal_test +
abnormal_test = 1479 beats), reporting precision, recall, F1, and the full confusion matrix —
not just accuracy, since with this much class imbalance accuracy alone would be misleading.

## 5. Results & Analysis

| Model | Threshold | Precision | Recall | F1 |
|---|---|---|---|---|
| ConvAE | 0.01721 | 0.978 | 0.987 | **0.982** |
| LSTMAE | 0.04036 | 0.960 | 0.950 | 0.955 |

Confusion matrices (test set, `[[TN, FP], [FN, TP]]`):

- ConvAE: `[[416, 23], [14, 1026]]`
- LSTMAE: `[[398, 41], [52, 988]]`

ConvAE wins clearly, and the margin isn't small — it makes roughly half as many mistakes in
both directions (23 false positives vs. 41, and 14 false negatives vs. 52).

![Reconstruction error distributions, normal vs. abnormal, for both models](figures/reconstruction_error_distributions.png)

*Figure 1: Reconstruction error (MAE) histograms for normal vs. abnormal test beats, ConvAE
(left) and LSTMAE (right), with the selected threshold marked.*

Figure 1 shows why. ConvAE's normal and abnormal error distributions barely overlap — there's a
clean gap right around the threshold. LSTMAE's distributions overlap noticeably more, especially
in the 0.03–0.05 range where blue and orange are mixed together, which is exactly where the extra
false positives and false negatives are coming from. This supports the hypothesis: the
convolutional model's local receptive fields do seem better suited to picking up the kind of
local shape distortion that separates a normal beat from an abnormal one.

![Example reconstructions, normal and abnormal beats, both models](figures/example_reconstructions.png)

*Figure 2: Example reconstructions on a normal beat (left column) and an abnormal beat (right
column), for ConvAE (top row) and LSTMAE (bottom row).*

Figure 2 is honestly the more interesting evidence, and it points to something more specific than
"ConvAE is just better." Look at the LSTMAE row: on *both* the normal and the abnormal beat, the
reconstruction goes completely flat after roughly timestep 65-70 — the decoder just stops
tracking the waveform and outputs a constant value for the rest of the sequence. ConvAE doesn't
do this; it tracks the full waveform shape throughout, including the sharp amplitude swing near
timestep 130 on the normal beat, and it at least attempts to follow the general shape of the
abnormal beat (with more noise/jitter, but not a flat line).

I think this points to a specific architectural limitation rather than just "LSTM has worse
capacity." The LSTM decoder gets the *same* repeated bottleneck vector as input at every decoding
timestep — it has no positional signal distinguishing timestep 70 from timestep 130, so it has to
track position purely through its own recurrent state, and it seems to lose that thread partway
through a 140-step sequence. ConvAE doesn't have this problem since its transposed convolutions
preserve spatial/positional structure by construction.

## 6. Discussion & Observation

**1. The "too-good autoencoder" paradox — if the model gets too good, it may reconstruct
anomalies well too and stop being useful for detection. How would you deliberately limit the
model to keep it sensitive?**

Looking at Figure 2, I don't think this dataset shows the paradox in its full form — neither
model reconstructs the abnormal beat as well as the normal one, which is the behavior you
actually want. But it's easy to see how it could happen with a bigger bottleneck: if I gave the
autoencoder, say, 128 latent dimensions instead of 16, it would have much more room to encode
fine-grained detail, including detail specific to the abnormal beat's shape, and reconstruction
error would probably stop being a useful anomaly signal since the model could just memorize
enough to reconstruct almost anything reasonably well. The bottleneck size is really the main
lever here — keeping it small forces the model to learn a compressed, "typical normal beat"
representation that doesn't generalize well to shapes it never saw in training, which is
precisely the property you want for anomaly detection to work. Training data size and how long
you train also matter in the same direction: train too long with too much capacity, and you risk
the model becoming supersensitive to whatever's in the training distribution, but it may also
start absorbing detail that doesn't belong there.

**2. If you added self-attention to the encoder, what might the attention weights reveal about
which part of a heartbeat carries the "normal" signature — and would attention genuinely help,
or just add capacity?**

I'd expect attention weights to concentrate around the QRS complex — the sharp central spike
visible in every beat in Figure 2 around timestep 0-15 — since that's the most information-dense
and diagnostically important part of a heartbeat; a lot of real abnormality types manifest as
distortions in or around that spike specifically. But I'm genuinely unsure it would help overall.
Given what I just said about the too-good-autoencoder paradox, adding attention is really just
adding model capacity and flexibility, and per my answer to Q1, more capacity is exactly the
direction that risks making the model too good at reconstructing everything, anomalies included.
It might help LSTMAE specifically with the positional-tracking problem I found in Figure 2 (since
attention would let the decoder reference actual encoder states instead of one static bottleneck
vector, which could fix the "goes flat after timestep 65" issue), but whether that net effect
improves anomaly detection or just makes the model reconstruct abnormal beats better too isn't
obvious to me without actually trying it.

## 7. Limitations & Next Steps

I only tested one bottleneck size (16) for both models — given the discussion above, a natural
follow-up would be to sweep bottleneck size and see whether F1 actually degrades at some point as
capacity increases, which would directly test the too-good-autoencoder hypothesis rather than
just reasoning about it. I also didn't compare against a non-autoencoder baseline like a
one-class SVM or Isolation Forest, which the handbook lists as a stretch goal and would help
contextualize whether the autoencoder approach is earning its complexity here or whether a
simpler method gets similar results on this particular dataset. The LSTMAE's positional-tracking
issue is also something I'd want to isolate more directly — e.g. by trying a version with
attention over encoder states (addressing Discussion Q2 empirically rather than just in theory)
to see whether that specifically fixes the flat-lining behavior in Figure 2 without also
collapsing the anomaly-detection signal.