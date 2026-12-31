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

Three additions use the same sequences and fits.

The paper trains probes on a random 20 percent of the positions of one sequence. Beliefs at
neighbouring positions are almost equal, so this split places near copies of the test positions in
the training set. The blocked split trains on one contiguous fifth of the analysis window, tests on
the rest after leaving out 100 positions on each side of the training block, and averages R² over
the 5 folds. The R² of every probe is reported next to a null distribution: the same probe fit
after shifting the beliefs in time against the activations by a random offset (20 offsets per
sequence), which keeps the slow changes of both series and removes their alignment. The R² of the
k-HMM belief against the true belief, with no fit, gives the part of the belief that the last k
tokens determine.

The paper scores one measurement position per sequence. The intervention stage scores three
held-out positions spread over the window (option `--n_measure`), and records the KL from each
target to the unedited prediction as the reference that an edit has to reduce.

The paper's steering edit moves the activations along the embedding of the belief (the affine map
from belief to activation). Two further edits change the residual stream by the same norm: along
the rows of the pseudo-inverse of the probe (the smallest edit that changes the probe readout by
the same amount), and along a random direction. After every edit the residual stream at the
measurement position is read out with the probe of the edited layer and of the last layer, so that
the change of the decoded belief and the change of the prediction are measured separately.

## Differences from the paper

| Item | Paper | This repository |
|---|---|---|
| Models | Six models, 2B to 9B | Qwen3.5-4B |
| Parametrizations | All 40 HMMs | The four representative parametrizations by default, all 40 with `--scope all` |
| Sequences | 10 per HMM, sampled with the authors' generator | 10 per HMM, sampled with an independent generator (seeds 0 to 9), so the sequences differ |
| Precision and kernels | float16 | float16, with the reference PyTorch kernels for the linear-attention layers of Qwen3.5 unless `flash-linear-attention` is installed |
| Probe split | Random 20 percent of the window | Random 20 percent as in the paper, and the blocked split of the extension |
| Intervention measurement | One position per sequence, every layer | Three positions per sequence, every second layer and the last layer |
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
python run.py --stage smoke                                # one short sequence: alignment, timing, chunked-pass check
python run.py --stage collect --scope representative       # C1 and C2 on the four representative HMMs
python run.py --stage intervene --n_measure 3 --layers 0 2 4 6 8 10 12 14 16 18 20 22 24 26 28 30 31
python run.py --stage collect --scope rest                 # C1 and C2 on the other 36 HMMs
python run.py --stage figures                              # figures and tables of REPORT.md
```

Options of the stage scripts (`--model`, `--families`, `--scope`, `--n_seeds`, `--layers`, `--k`,
`--n_measure`, `--rules`) pass through `run.py`. The collect stage writes one table per HMM and one
file per sequence to `results/<model>/collect/`, so that the representative and the remaining HMMs
can run separately.

## GPU queue

The runs reported under Results used the kernels of `flash-linear-attention` (with
`triton-windows`) on one 24 GB GPU. The package `causal-conv1d` was not installed, so the
convolutions of the linear-attention layers used the reference PyTorch implementation. The smoke
test ran on one 20,000-token Mess3 sequence: one chunked pass over all 32 layers took 5 s at a peak
of 11.7 GB, and the chunked pass agreed with a single pass to a relative difference of 2.8e-3 in
float16.

| Stage | Work | GPU time (h) | Source |
|---|---|---|---|
| collect, representative | 4 HMMs × 10 sequences of 20,000 tokens, 32 layers, 4 splits, 22 null fits | 0.6 (51 s per sequence) | measured |
| intervene, representative | 40 sequences × 3 positions × 17 layers × 3 values of k × 3 conditions × 4 edit rules | 2.8 (255 s per sequence) | measured |
| collect, other 36 HMMs | 360 sequences | 5.1 | measured, 51 s per sequence |

The probes are fit through the smaller Gram matrix of the training rows, which gives the same
weights as the pseudo-inverse of the design matrix (largest difference 2e-6 in R² on the runs
above) at a fraction of the cost.

## Layout

```
bic/hmm.py              HMM families, sampling, belief states, k-HMM baseline, KL
bic/configs.py          the 40 HMMs, sequence layout, paper values for Qwen3.5-4B
bic/model.py            model loading, letter alignment, chunked residual-stream extraction, prediction
bic/probes.py           least-squares probes with bias, random and blocked splits, controls, circular shifts
bic/interventions.py    encoder and embedding per layer, target beliefs, edit rules
scripts/00_smoke.py     pipeline check
scripts/01_collect.py   prediction KL, probes, null distributions, per-position data (C1, C2)
scripts/02_intervene.py patching, steering, the edit comparison, probe readouts (C3, extension)
scripts/04_figures.py   figures and tables of REPORT.md
scripts/05_summary_figures.py  the two figures of SUMMARY.pdf
run.py                  entry point
REPORT.md               results, from the question to the interventions
SUMMARY.tex, SUMMARY.pdf  two-page summary of the findings (pdflatex SUMMARY.tex)
WRITEUP.md              write-up of the reproduction for the GEAR course
slides/                 presentation slides (python slides/make_slides.py)
tests/                  CPU tests of the HMM, probe, and edit code
```

## Results

`REPORT.md` presents the results for Qwen3.5-4B, with 10 sequences of 20,000 letters per HMM and
the analysis on the last 5,000 positions: the four processes and their belief sets, the prediction
against the k-HMM baselines, the probes under four splits against their null distributions, the
geometry of the activations, the comparison with Table 3 of the paper over all 40 HMMs, and the
edits. The edits and the figures of single sequences use the representative parametrization of
each family. The tables are
written by `python run.py --stage figures` to `results/Qwen3.5-4B/tables_report.md`, and the
figures to `results/Qwen3.5-4B/figures/`.

| Claim | Result on the representative HMMs |
|---|---|
| C1 | Met. The model KL is below the 1-HMM KL for all 40 HMMs, with median matched orders k* of 3.5 to 4.2 letters per family |
| C2 | Met. The median peak R² over the 10 parametrizations under the random split is 0.984, 0.889, 0.993, and 0.995 (Mess3, Arch, Wing, Strata), against 0.987, 0.908, 0.993, and 0.995 in the paper. Under the blocked split the medians are 0.979, 0.845, 0.986, and 0.988, and all circular-shift null values are below zero |
| C3 | Met for the past conditions. Patching gives 0.008 nats to the target against 0.313 nats to the true belief over 120 positions. The random control gives 0.186 against 0.220 nats under patching and 0.210 against 0.211 nats under steering |

The C3 values come from the representative parametrization of each family. The raw files of the first run, which used one measurement position
per sequence and no circular-shift null, are kept in `results/Qwen3.5-4B/run1/`.
