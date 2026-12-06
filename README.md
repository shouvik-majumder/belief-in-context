# Belief state geometry in context

A reproduction, on one 24 GB GPU, of

> Balcells, Lee, Rastogi, Riechers, Shai, and Poncini, *Large Language Models Develop Belief State
> Geometry In-Context*, NeurIPS 2026 ([arXiv:2609.17376](https://arxiv.org/abs/2609.17376)).
> Original code: [andrewjlee0/belief-state-geometry-in-context](https://github.com/andrewjlee0/belief-state-geometry-in-context).

The code in this repository is a reimplementation written from the paper and from a reading of the
original code. The original repository carries no license, so no code is copied from it. This
repository is not affiliated with the authors.

## Overview

A hidden Markov model (HMM) emits tokens while it moves between hidden states that are not
observed. The belief state at a position is the posterior distribution over the hidden states
given the tokens seen so far. It is the quantity that an optimal next-token predictor must track,
and the set of belief states that a process can reach has a characteristic shape in the
probability simplex.

The paper writes 20,000 tokens sampled from an HMM into the context of a pretrained language model
as space-separated letters (" F Q V F Q ..."), with no instruction and no fine-tuning. It then
tests three statements on the last 5,000 positions of the sequence.

1. The model predicts the next letter well in context. Its predictions are compared with those of
   the k-HMM baseline, which predicts from the belief computed on the last k tokens only.
2. The belief state is linearly decodable from the residual stream. A probe is a least-squares
   linear map from the activations at one layer to the belief, fit on 20 percent of the positions
   and scored by R² on the rest.
3. The decoded subspace is used by the model. Patching (replacing the activations at the last k
   positions with the embedding of another belief) and steering (adding the difference of the
   embeddings of the target and the true belief) move the model's prediction toward the
   prediction of the injected belief.

## Claims tested

The model is Qwen3.5-4B, one of the six models of the paper.

| # | Claim | Paper value | Reproduced if |
|---|---|---|---|
| C1 | The model's in-context prediction is closer to the true next-token probabilities than the 1-HMM baseline on all four families | Section 4, Figure 2 (Qwen3.5-9B: matched order k* of 4.2 to 11.0 on the representative parametrizations) | Mean KL of the model below the 1-HMM KL for every family, over 10 sequences |
| C2 | Belief states are linearly decodable with high R² at the peak layer, far above the shuffled and Dirichlet controls | Table 3, Qwen3.5-4B, median peak R² (random split): Mess3 0.987, Arch 0.908, Wing 0.993, Strata 0.995 | Median peak R² within 0.03 of the paper per family, and control R² below 0.1 |
| C3 | Patching and steering in the final third of layers move the prediction toward the injected belief, and the random-belief control does not | Section 6.2 (b), Figure 7 (figure only, no numbers in the text) | KL to the target below KL to the true belief for the past-inconsistent condition, and no such drop for the random control, averaged over the final third of layers at k = 10 |

## Extension

Two additions use the same sequences and fits.

The paper scores one measurement position per sequence. The option `--n_measure` scores several
held-out positions per sequence, so that the intervention results carry error bars over positions
as well as over sequences.

The paper's steering edit moves the activations along the embedding of the belief (the affine map
from belief to activation). Two further edits change the residual stream by the same norm: along
the rows of the pseudo-inverse of the probe (the smallest edit that changes the probe readout by
the same amount), and along a random direction. The comparison tests whether the direction in which
the belief is written into the residual stream is the direction that the model reads, or whether
any edit that moves the probe readout has the same effect.

## Differences from the paper

| Item | Paper | This repository |
|---|---|---|
| Models | Six models, 2B to 9B | Qwen3.5-4B (a second model is optional, see the GPU queue) |
| Parametrizations | All 40 HMMs | The four representative parametrizations by default, all 40 with `--scope all` |
| Sequences | 10 per HMM, sampled with the authors' generator | 10 per HMM, sampled with an independent generator (seeds 0 to 9), so the sequences differ |
| Precision and kernels | float16 | float16, with the reference PyTorch kernels for the linear-attention layers of Qwen3.5 unless `flash-linear-attention` is installed |
| Intervention measurement | One position per sequence | One position by default, more with `--n_measure` |
| Section 6 (a), tuned lens, k-suffix and transfer probes | Reported | Not reproduced |

## Installation

```
pip install -r requirements.txt
```

The model is loaded from the Hugging Face cache or downloaded on first use (about 9 GB for
Qwen3.5-4B). The linear-attention layers of Qwen3.5 use the kernels of `flash-linear-attention`
when the package is installed (on Windows together with `triton-windows`), and the reference
PyTorch implementation otherwise. Both give the same activations up to floating-point error.

## Usage

```
python run.py --stage smoke                  # one short sequence: alignment, timing, chunked-pass check
python run.py --stage all                    # C1 to C3 on the four representative HMMs
python run.py --stage collect --scope all    # C1 and C2 on all 40 HMMs
python run.py --stage summarize              # tables and figures in results/Qwen3.5-4B/
```

Options of the stage scripts (`--model`, `--families`, `--n_seeds`, `--layers`, `--k`,
`--n_measure`, `--rules`) pass through `run.py`.

## GPU queue

The runs reported under Results used the kernels of `flash-linear-attention` (with
`triton-windows`) on one 24 GB GPU. The package `causal-conv1d` was not installed, so the
convolutions of the linear-attention layers used the reference PyTorch implementation. The smoke
test ran on one 20,000-token Mess3 sequence: one chunked pass over all 32 layers took 5 s at a peak
of 11.7 GB, and the chunked pass agreed with a single pass to a relative difference of 2.8e-3 in
float16.

| Stage | Work | GPU time (h) | Source |
|---|---|---|---|
| collect, representative | 4 HMMs × 10 sequences of 20,000 tokens | 1.7 (156 s per sequence) | measured |
| intervene, representative | 40 sequences × 32 layers × 3 values of k × 3 conditions × 4 edit rules | 2.1 (193 s per sequence) | measured |
| collect, all | 40 HMMs × 10 sequences | 17 | estimated from the measured collect time |
| second model (Llama-3.2-3B, gated) | collect and intervene, representative | 4 to 6 | estimated |

## Layout

```
bic/hmm.py            HMM families, sampling, belief states, k-HMM baseline, KL
bic/configs.py        the 40 HMMs, sequence layout, paper values for Qwen3.5-4B
bic/model.py          model loading, letter alignment, chunked residual-stream extraction, prediction
bic/probes.py         least-squares probes with bias, splits, controls
bic/interventions.py  encoder and embedding per layer, target beliefs, edit rules
scripts/00_smoke.py   pipeline check
scripts/01_collect.py prediction KL and probes (C1, C2)
scripts/02_intervene.py patching, steering, and the edit comparison (C3, extension)
scripts/03_summarize.py tables and figures
run.py                entry point
tests/                CPU tests of the HMM, probe, and edit code
```

## Results

All values come from Qwen3.5-4B on the representative parametrization of each family, with 10
sequences of 20,000 tokens per HMM (seeds 0 to 9) and the analysis on the last 5,000 positions.
The tables are written by `python run.py --stage summarize` to `results/Qwen3.5-4B/tables.md`.

### Prediction and probes (C1, C2)

KL is the Kullback-Leibler divergence, in nats, from the true next-token distribution to the
prediction, averaged over the analysis window and then over the 10 sequences. The matched order k*
is the number of past tokens at which the KL of the k-HMM baseline reaches the KL of the model,
interpolated linearly between integer values of k, given as the median over the 10 sequences. R²
is the coefficient of determination of the belief probe on held-out positions. A negative R² means
that the probe predicts the held-out targets worse than their mean does. R² is averaged over the
sequences at each layer, and the peak layer is the layer with the highest mean R² under the random
split. The random split trains the probe on a random 20 percent of the window positions, and the
contiguous split trains it on the first 20 percent. The held-out-sequence split scores the probe
fit on the sequence with the previous seed, which gives 9 values per HMM. The contiguous and
held-out-sequence columns are the maxima over layers of the mean R². The shuffled control fits the
probe to the beliefs in permuted order, and the Dirichlet control fits it to beliefs drawn from a
symmetric Dirichlet distribution. Both controls are scored at the peak layer under the random split.

| Family | KL model (nats) | KL 1-HMM (nats) | k* (tokens) | Peak layer | R² random | Paper | R² contiguous | Paper | R² held-out sequence | Paper | R² shuffled | R² Dirichlet |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Mess3 | 0.0179 | 0.1753 | 4.26 | 31 | 0.982 | 0.987 | 0.976 | 0.982 | 0.974 | 0.977 | -2.279 | -2.268 |
| Arch | 0.0172 | 0.0791 | 9.03 | 18 | 0.827 | 0.908 | 0.647 | 0.848 | 0.635 | 0.831 | -1.989 | -1.946 |
| Wing | 0.0095 | 0.0789 | 5.72 | 19 | 0.993 | 0.993 | 0.980 | 0.987 | 0.983 | 0.986 | -6.236 | -6.070 |
| Strata | 0.0136 | 0.0775 | 4.81 | 2 | 0.984 | 0.995 | 0.969 | 0.989 | 0.964 | 0.982 | -10.060 | -10.416 |

The paper values are from Table 3 of the paper for Qwen3.5-4B and are medians over the 10
parametrizations of each family. The values of this repository come from the representative
parametrization alone, with 10 sequences each, so each pair in the table compares two different
statistics. The comparison for Arch, 0.827 against 0.908 under the random split and 0.635 against
0.831 under the held-out-sequence split, is therefore a comparison of one parametrization with the
median of ten.

On this evidence the criterion of C1 is met for all four families. The KL of the model is below
the 1-HMM KL by a factor of 4.6 (Arch) to 9.8 (Mess3), and the matched orders lie between 4.3 and
9.0 tokens. The paper reports matched orders for Qwen3.5-9B only. The criterion of C2 is met for
Mess3, Wing, and Strata, whose peak R² under the random split lies within 0.03 of the paper value
(differences of -0.005, 0.000, and -0.011). The criterion is not met for Arch (difference of
-0.081). The control R² is below 0.1 for all four families, with values between -10.4 and -1.9.

The R² under the random split is high already at layer 0, the output of the first decoder block.
At this layer it is 0.974 for Mess3 (0.968 to 0.978 over the 10 sequences) and 0.950 for Strata
(0.938 to 0.956), against peak values of 0.982 and 0.984. For these two HMMs a large part of the
belief is therefore predictable from a representation that one block computes from the embeddings
of recent tokens. Under the contiguous split the mean R² at layer 0 is 0.721 for Mess3 and -0.765
for Strata. The k-suffix probes of Section 6 (a) of the paper are not reproduced.

![Mean R² by layer](results/Qwen3.5-4B/figures/r2_by_layer.png)

The figure `results/Qwen3.5-4B/figures/r2_by_layer.png` shows the mean R² under the random split against the layer
for each family.

![KL against k](results/Qwen3.5-4B/figures/kl_vs_k.png)

The figure `results/Qwen3.5-4B/figures/kl_vs_k.png` shows the KL of the k-HMM baseline against k from 0 to 12 for
each family, with the KL of the model as a dotted horizontal line of the same color.

### Interventions (C3, extension)

Each edit changes the residual stream at one layer over the last k = 10 positions of the sequence.
The target beliefs at these positions come from a donor sequence, the sequence with the next seed.
The past-consistent target is the true belief at position N - k, with N the last position of the sequence, updated over the last k tokens of
the donor. The past-inconsistent target is the sequence of beliefs of the donor itself at the same
positions. The random target is drawn from a symmetric Dirichlet distribution. KL to target is the
KL from the next-token distribution of the target belief to the prediction of the edited model, and
KL to true is the KL from the true next-token distribution to the same prediction. For the random
condition, KL to target is computed against the past-inconsistent target. The prediction is
measured at the last position of each sequence. Each row averages 440 values (40 sequences × 11
layers, layers 21 to 31). The standard error (SE) is computed over these 440 values, which are not
independent across the layers of one sequence. The rules probe_dir and random_dir are the edits of
the extension, at the norm of the steering edit.

| Rule | Condition | KL to target (nats) | SE (nats) | KL to true (nats) | SE (nats) |
|---|---|---|---|---|---|
| patch | past-consistent | 0.0085 | 0.0004 | 0.3200 | 0.0185 |
| patch | past-inconsistent | 0.0079 | 0.0004 | 0.3496 | 0.0187 |
| patch | random | 0.1896 | 0.0108 | 0.1914 | 0.0095 |
| steer | past-consistent | 0.0183 | 0.0019 | 0.2912 | 0.0176 |
| steer | past-inconsistent | 0.0183 | 0.0017 | 0.3175 | 0.0170 |
| steer | random | 0.2347 | 0.0127 | 0.1597 | 0.0078 |
| probe_dir | past-consistent | 0.3482 | 0.0234 | 0.0215 | 0.0016 |
| probe_dir | past-inconsistent | 0.3671 | 0.0229 | 0.0219 | 0.0017 |
| probe_dir | random | 0.3907 | 0.0249 | 0.0217 | 0.0017 |
| random_dir | past-consistent | 0.3841 | 0.0263 | 0.0207 | 0.0015 |
| random_dir | past-inconsistent | 0.4012 | 0.0259 | 0.0212 | 0.0016 |
| random_dir | random | 0.4005 | 0.0254 | 0.0199 | 0.0015 |
| none (unedited) | | | | 0.0191 | |

Patching and steering give a KL to target below the KL to true for both past conditions, with
0.008 to 0.018 nats to the target against 0.29 to 0.35 nats to the true distribution. The random
control gives no such drop. Under patching its KL to target is 0.190 and its KL to true is 0.191, a
difference smaller than one SE. Under steering its KL to target, 0.235, is above its KL to true,
0.160. On this evidence the criterion of C3 is met.

The probe_dir and random_dir edits leave the KL to the true distribution at 0.020 to 0.022 nats
for all three conditions, close to the unedited value of 0.019 nats, on this evidence of 40
sequences with one measurement position each. The change of the probe readout under the probe_dir
edit was not measured.

![KL of the edited model by layer](results/Qwen3.5-4B/figures/edits_by_layer.png)

The figure `results/Qwen3.5-4B/figures/edits_by_layer.png` shows, for patching and steering at k = 10, the KL to the
target (solid) and to the true distribution (dotted) against the layer of the edit for each
condition, with the unedited KL as a black dotted line.
