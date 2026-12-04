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

No full stage has been run. The smoke test ran once on a 4,000-token Mess3 sequence: one chunked
pass over all 32 layers took 29 s at a peak of 11.3 GB, and the chunked pass agreed with a single
pass to a relative difference of 3e-3 in float16. The figures below are estimates scaled from that
run.

| Stage | Work | Estimated GPU-hours |
|---|---|---|
| collect, representative | 4 HMMs × 10 sequences of 20,000 tokens | 2 |
| intervene, representative | 40 sequences × 32 layers × 3 values of k × 3 conditions × 4 edit rules | 3 to 5 |
| collect, all | 40 HMMs × 10 sequences | 17 |
| second model (Llama-3.2-3B, gated) | collect and intervene, representative | 4 to 6 |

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

To be filled from `results/Qwen3.5-4B/tables.md`.

| Family | KL model | KL 1-HMM | k* | Peak R² (random) | Paper | Held-out sequence | Paper | Shuffled control |
|---|---|---|---|---|---|---|---|---|
| Mess3 | | | | | 0.987 | | 0.977 | |
| Arch | | | | | 0.908 | | 0.831 | |
| Wing | | | | | 0.993 | | 0.986 | |
| Strata | | | | | 0.995 | | 0.982 | |
