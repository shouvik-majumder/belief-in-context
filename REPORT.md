# Belief states of hidden Markov models in the residual stream of Qwen3.5-4B

Report of the reproduction of Balcells et al. (2026), *Large Language Models Develop Belief State
Geometry In-Context* ([arXiv:2609.17376](https://arxiv.org/abs/2609.17376)), on the four HMM
families. Sections 3 to 7 and 9 use the representative parametrization of each family, and
Section 8 uses all ten parametrizations of each family. The repository README describes the code, the
differences from the paper, and the commands. All numbers below come from
`results/Qwen3.5-4B/tables_report.md`, written by `python run.py --stage figures`.

## 1. Question

A language model that reads a long stream of letters produced by a hidden Markov model (HMM) can
predict the next letter well only if it keeps track of which hidden state the process is probably
in. The probability distribution over the hidden states given the letters seen so far is the belief
state. The report asks three questions about Qwen3.5-4B, a pretrained model that receives no
instruction and no fine-tuning:

1. How well does the model predict the next letter, compared with an observer that knows the HMM
   and sees only the last k letters?
2. Can the belief state be read out of the residual stream with a linear map, and how far is that
   readout above what the same map reaches on data with no aligned belief?
3. Does the model use the decoded representation, so that writing another belief into it changes
   the prediction toward the prediction of that belief?

## 2. Input and output

One sequence is 20,000 letters sampled from one HMM, written as space-separated capital letters
(" F Q V F Q ..."), so that every letter is one model token. The model reads the sequence in one
causal pass. All measurements use the last 5,000 positions (positions 15,000 to 19,999), where the
model has seen at least 15,000 letters of context. There are 10 sequences per HMM (seeds 0 to 9).

Three quantities are recorded at every position of this window:

| Quantity | Shape per sequence | Meaning |
|---|---|---|
| True belief | 5,000 × number of states | Posterior over the hidden states after the letters so far, computed exactly from the HMM (Bayes update) |
| True next-letter probabilities | 5,000 × number of letters | The belief multiplied by the emission matrix, the best possible prediction |
| Residual stream | 5,000 × 2,560 at each of 32 layers | Output of each decoder block of the model at the position of the letter |

The model's prediction is its softmax over the full vocabulary, restricted to the letters. The
mass that the model assigns to other tokens counts as error in the KL divergence.

## 3. The four processes

![The four HMMs](results/Qwen3.5-4B/figures/fig1_processes.png)

Figure 1 shows each process in one row. The first two panels give the probability of moving from
each hidden state to each other state and the probability of each letter in each state. The third
panel shows 60 consecutive positions: the letters, the true hidden state as a coloured bar, and
below it the belief of an observer that knows the HMM and has seen every earlier letter. The last
panel places all 5,000 beliefs of the window in the probability simplex, the triangle (or, for four
states, the square view of the tetrahedron) whose corners are certainty about one state. The colour
of a point mixes the colours of the states in proportion to the belief.

All four processes are sticky. The hidden state stays the same with probability 0.96 to 0.99 at
each step, so a state lasts for tens to hundreds of letters, and the observer has to infer from
the recent letters which state is active.

Mess3 has three states and three letters. Each state emits one letter rarely (probability 0.03)
and the other two equally often. The missing letter identifies the state. After a switch the
belief moves to a new corner within a few letters, and the beliefs lie close to the corners and
edges of the triangle.

Arch has four states and three letters, with emission probabilities that overlap strongly, so
that a few letters do not identify the state. The emission matrix has rank 3 for 4 states, so one
direction of change of the belief leaves the next-letter probabilities unchanged. The beliefs fill
the interior of the tetrahedron, and the belief changes slowly over many letters.

Wing has three states and two letters. States s0 and s2 both emit Q with probability 0.99 and
differ only in how they move to other states. A run of Q letters cannot tell s0 from s2, and the
belief drifts along a curve between them while the run lasts. An F moves the belief toward s1.

Strata has three states and two letters. State s2 emits only Q, and states s0 and s1 emit F with
probability 0.37 and 0.52. Every F rules out s2 at once, and every Q raises its probability. The
beliefs therefore lie on horizontal layers, one for each number of Q letters since the last F.

## 4. Expectations

An observer that knows the HMM and sees every letter has a KL of zero to the true next-letter
probabilities. The k-HMM baseline is the same observer with a memory of the last k letters only,
starting from the long-run state frequencies. Its KL falls as k grows. The matched order k* of
the model is the memory at which the k-HMM baseline is as accurate as the model, so a model with
k* = 5 predicts as well as an ideal observer of the last five letters. The 0-HMM baseline, which
predicts from the long-run letter frequencies, and the 1-HMM baseline are the reference points that
a model with no use of context, or of one letter of context, would reach.

A linear probe that reads the belief from the residual stream with R² close to 1 would show that
the belief is a linear function of the activations. Two points limit what R² can show here. The
belief changes slowly, so neighbouring positions carry almost the same belief and almost the same
activations. A probe trained on a random 20 percent of the positions, the split of the paper,
always has a near copy of each test position in its training set. The blocked split of this
report trains on one contiguous fifth of the window and tests on the rest, leaving out 100
positions on each side of the training block (5 folds, mean R² over the folds). Second, part of the
belief is fixed by the last few letters, which the model sees directly. The R² that the k-HMM
belief itself reaches against the true belief, with no fit, measures that part.

The null distribution of the probe is the R² of the same probe at the same layer, under the same
blocked split, when the beliefs are shifted in time against the activations by a random offset of
500 to 4,500 positions (circular shift, 20 offsets per sequence, 200 values per HMM). The shift keeps
the slow changes of both series and removes their alignment. The shuffled and Dirichlet controls of
the paper, which replace the beliefs by a permutation of themselves or by random points of the
simplex, are reported next to it. The probe is ordinary least squares with 2,560 inputs and 1,000
training positions, so it fits the training positions exactly. On targets without aligned
information it extrapolates badly, and its null R² lies below zero.

## 5. Prediction

![Prediction](results/Qwen3.5-4B/figures/fig2_prediction.png)

Figure 2 shows, in the first column, 150 positions of seed 0 with the true probability of one letter
(black), the probability that the model assigns to it (blue), and the 1-HMM baseline (dashed). The
model follows the switches of the true probability within a few letters. The second column shows
the KL of every token in the window (dots, 50,000 per family pooled over 10 sequences, 400 drawn
per group) and the mean of each sequence (diamonds), for the model and for k-HMM baselines with
k = 1 to 12. The third column shows k* for each sequence.

| Family | Sequences | KL model (nats) | KL 1-HMM (nats) | KL 4-HMM (nats) | KL 12-HMM (nats) | Tokens with model below 1-HMM | k* (median, tokens) |
|---|---|---|---|---|---|---|---|
| Mess3 | 10 | 0.0179 [0.0171, 0.0189] | 0.1753 [0.1744, 0.1762] | 0.0201 [0.0195, 0.0207] | 0.0001 [0.0000, 0.0001] | 0.956 | 4.26 |
| Arch | 10 | 0.0172 [0.0164, 0.0179] | 0.0791 [0.0743, 0.0845] | 0.0404 [0.0392, 0.0416] | 0.0113 [0.0108, 0.0118] | 0.709 | 9.03 |
| Wing | 10 | 0.0095 [0.0088, 0.0102] | 0.0789 [0.0769, 0.0811] | 0.0209 [0.0199, 0.0219] | 0.0007 [0.0006, 0.0008] | 0.842 | 5.72 |
| Strata | 10 | 0.0136 [0.0124, 0.0148] | 0.0775 [0.0747, 0.0798] | 0.0209 [0.0203, 0.0215] | 0.0004 [0.0004, 0.0005] | 0.691 | 4.81 |

Brackets are 95 percent bootstrap intervals over the 10 sequences. In all four families the mean
KL of the model is 4.6 to 9.8 times lower than that of the 1-HMM baseline, and the intervals do not
overlap. The model is below the 1-HMM baseline on 69 to 96 percent of the individual tokens. The
model is also far from the ideal observer. A 12-HMM reaches 0.0001 to 0.0113 nats, and the matched
orders lie between 4.3 and 9.0 letters, with a spread of about one letter across sequences.

## 6. Linear readout of the belief

![Probes](results/Qwen3.5-4B/figures/fig3_probes.png)

Figure 3 shows, in the first column, the held-out R² of the probe at every layer, for each sequence
(thin lines) and averaged over sequences (thick lines), under the blocked split (blue) and the
random split of the paper (orange). The grey lines are the R² of the 1-HMM and 4-HMM beliefs
without a probe. The second column shows, for each sequence, the R² at the layer where the blocked
R² peaks, under four splits, next to the three null distributions and the three references.
Values below −3 are counted at the bottom of the panel.

| Family | Blocked | Random (paper split) | Paper, random | Contiguous | Held-out sequence | Circular shift, 95th percentile | 4-HMM belief | k*-HMM belief |
|---|---|---|---|---|---|---|---|---|
| Mess3 | 0.978 [0.977, 0.979] | 0.983 [0.981, 0.984] | 0.987 | 0.977 [0.976, 0.979] | 0.958 [0.937, 0.974] | −1.25 | 0.923 [0.920, 0.926] | 0.932 [0.928, 0.935] |
| Arch | 0.626 [0.568, 0.673] | 0.816 [0.803, 0.832] | 0.908 | 0.659 [0.605, 0.704] | 0.588 [0.539, 0.631] | −0.91 | 0.344 [0.316, 0.372] | 0.606 [0.581, 0.630] |
| Wing | 0.979 [0.976, 0.981] | 0.991 [0.991, 0.992] | 0.993 | 0.980 [0.977, 0.983] | 0.938 [0.849, 0.983] | −2.56 | 0.763 [0.749, 0.775] | 0.823 [0.803, 0.840] |
| Strata | 0.968 [0.966, 0.970] | 0.976 [0.973, 0.979] | 0.995 | 0.970 [0.967, 0.972] | 0.947 [0.923, 0.963] | −2.54 | 0.754 [0.740, 0.766] | 0.814 [0.803, 0.824] |

Model values are means over 10 sequences with 95 percent bootstrap intervals. The circular-shift
null has 200 values per family. The paper values are medians over the 10 parametrizations of each
family (Table 3 of the paper), so each comparison sets one parametrization against a median of ten.

In all four families the probe R² is above every value of all three null distributions. The
highest null value of any family is −0.84 (Arch, circular shift), and the lowest model value is
0.41 (Arch, seed 1).

The split changes the result for Arch. Under the random split of the paper the Arch probe reaches
0.816, and under the blocked split it reaches 0.626. For the other three families the two splits
differ by 0.005 to 0.012 at the peak layer. At layer 0 the gap is large in every family:

| Family | Layer 0, random split | Layer 0, blocked split | Layer 0, contiguous split |
|---|---|---|---|
| Mess3 | 0.974 | 0.796 | 0.721 |
| Arch | 0.688 | −3.618 | −4.822 |
| Wing | 0.929 | −1.358 | −3.329 |
| Strata | 0.950 | −0.113 | −0.765 |

The random split therefore credits the first layer with a readout that does not generalize to
positions away from the training rows. Under the blocked split the mean readout is within 0.03 of its
maximum from layer 2 on for Mess3 and Strata and from layer 6 on for Wing. For Arch it rises from
0.43 at layer 2 to 0.56 at layer 6 and to about 0.6 in the last third of the layers.

The last two columns of the main table compare the probe with the part of the belief that the last
few letters determine. For Mess3 the 4-HMM belief alone reaches 0.923 against 0.978 for the probe,
so most of the readout is available from the last four letters. For Wing and Strata the probe
(0.979 and 0.968) is above the belief of an ideal observer with the model's own memory k* (0.823
and 0.814). For Arch the probe (0.626) and the k*-HMM belief (0.606) have overlapping intervals. The
k-HMM beliefs enter this comparison without a fit, while the probe is fit to the true belief, so
the comparison bounds what the last k letters determine and does not test which letters the model
uses.

## 7. Geometry of the activations

![Geometry](results/Qwen3.5-4B/figures/fig4_geometry.png)

Figure 4 shows, for seed 0 of each family, the true beliefs (first column) and the beliefs decoded
from the peak layer by probes fit on other folds of the blocked split (second column), with the
same colour for the same position in both panels. The third and fourth columns project the
activations of the same layer onto their first three principal components (PCs) with the same
colours, and the fifth column colours the projection by the current letter.

The decoded beliefs reproduce the corners and edges where the true beliefs concentrate: the three
corners of Mess3, the edge s0 to s2 and the corner s1 of Wing, and the top corner and the bottom
edge of Strata. The fine structure is blurred. The layers of Strata are visible only as a few
bands, and the Arch decoding fills a smaller region than the true beliefs.

The top PCs of the activations are dominated by the current letter. In every family the first two
PCs separate the positions into one cluster per letter (fifth column), and the belief varies inside
each cluster (third and fourth columns). The belief is therefore a linear direction of smaller
variance than the identity of the current letter, and a projection on the top PCs alone does not
show the simplex.

![Decoded beliefs by layer](results/Qwen3.5-4B/figures/fig5_layers.png)

Figure 5 shows the decoded beliefs of seed 0 at six layers. At layer 0 the decoded points form separate
clusters and leave the simplex for Arch, Wing, and Strata. From layer 2 (Mess3, Strata) or layer 8
(Wing, Arch) onward the decoded points take the shape of the true belief set and change little
with depth.

## 8. All forty HMMs

Sections 5 to 7 use one parametrization per family, while Table 3 of the paper reports the median
over the ten parametrizations of each family. To compare with the paper on its own statistic, the
prediction and the probes were measured on all 40 HMMs (10 sequences each, 400 sequences). For each
HMM, the R² of each layer is averaged over the 10 sequences, and the peak R² is the maximum over
layers. The null of each HMM is the largest of its 200 circular-shift values.

![All parametrizations](results/Qwen3.5-4B/figures/fig8_all_hmms.png)

Figure 8 shows one point per HMM. The upper panels show the peak R² under the four splits and the
null, with the paper medians in red and a break in the y axis at 0.55. The lower panels connect the
KL of the model to the KL of the 1-HMM baseline for each HMM.

| Family | Random | Paper | Contiguous | Paper | Held-out sequence | Paper | Blocked | Circular-shift null, largest |
|---|---|---|---|---|---|---|---|---|
| Mess3 | 0.984 [0.937, 0.996] | 0.987 | 0.979 [0.920, 0.995] | 0.982 | 0.976 [0.899, 0.995] | 0.977 | 0.979 [0.918, 0.995] | −1.15 [−31.90, −0.83] |
| Arch | 0.889 [0.827, 0.923] | 0.908 | 0.841 [0.647, 0.893] | 0.848 | 0.833 [0.635, 0.897] | 0.831 | 0.845 [0.599, 0.902] | −1.08 [−1.65, −0.80] |
| Wing | 0.993 [0.992, 0.996] | 0.993 | 0.986 [0.962, 0.994] | 0.987 | 0.986 [0.980, 0.994] | 0.986 | 0.986 [0.964, 0.995] | −2.24 [−8.24, −1.95] |
| Strata | 0.995 [0.960, 0.999] | 0.995 | 0.987 [0.835, 0.997] | 0.989 | 0.984 [0.898, 0.995] | 0.982 | 0.988 [0.862, 0.998] | −9.11 [−11.20, −1.38] |

Peak R², median over the 10 parametrizations of each family with the range in brackets. Paper:
Table 3, Qwen3.5-4B.

| Family | KL model (nats) | KL 1-HMM (nats) | k* |
|---|---|---|---|
| Mess3 | 0.0181 [0.0173, 0.0230] | 0.1197 [0.0500, 0.2389] | 4.2 [2.5, 4.8] |
| Arch | 0.0145 [0.0138, 0.0172] | 0.0413 [0.0260, 0.0791] | 3.6 [2.2, 9.0] |
| Wing | 0.0117 [0.0073, 0.0126] | 0.0442 [0.0220, 0.1020] | 3.5 [1.9, 7.4] |
| Strata | 0.0151 [0.0130, 0.0167] | 0.0537 [0.0303, 0.1074] | 3.6 [1.9, 6.5] |

Mean KL per HMM and median matched order per HMM, median over the 10 parametrizations with the range
in brackets.

The medians of this reproduction lie within 0.02 of the paper medians for all twelve pairs of family
and split, with the largest difference for Arch under the random split (0.889 against 0.908). The
KL of the model is below the KL of the 1-HMM baseline for all 40 HMMs. The lowest blocked R² of any
HMM (0.599) lies above the largest circular-shift null value of any HMM (−0.80).

The representative parametrization of Arch, with the parameter 0.99, has the lowest R² of its
family under every split, and its matched order (9.0) is the highest of its family. Across the
parametrizations of Arch from 0.90 to 0.99, the random-split R² falls from 0.92 to 0.83 and the
matched order rises from 2.2 to 9.0. The difference from the paper for Arch in Section 6 therefore
comes from the choice of the parametrization, and the family median agrees with the paper.

## 9. Editing the belief in the residual stream

### Question and method

A readout with high R² shows that the belief can be computed from the activations, and it does not
show that the model uses the decoded direction to predict. To test use, the residual stream at one
layer is changed so that it encodes another belief, and the prediction is compared with the
prediction that the other belief implies. For each sequence and layer, an encoder (activations to
belief, the probe) and an embedding (belief to activations) are fit by least squares on the training
positions. At the last k = 10 positions before a measurement position, the residual stream h is
replaced by the embedding of the target belief (patch) or shifted by the difference of the
embeddings of the target belief and of the true belief (steer). The target belief comes from a
donor sequence, the sequence with the next seed. The past-inconsistent target is the sequence of
donor beliefs at the same positions, and the past-consistent target continues the true belief at
position N − k with the donor letters. Each sequence has three measurement positions spread over the
window, which gives 30 positions per HMM.

The edit is scored by the KL from the next-letter probabilities of the target belief to the
prediction. Two references give the null. The unedited prediction scored against the same target
measures how far the target is before any edit. The random-target control writes a belief drawn
from a symmetric Dirichlet distribution and scores the prediction against the donor target, so an
edit that moves the prediction only because the residual stream was disturbed shows up there.

Two further edit rules test whether the direction of the edit matters. The probe direction applies
the change of decoded belief along the pseudo-inverse of the encoder, which is the smallest change
of the activations that moves the probe readout by the required amount. The random direction is a
random vector. Both edits are rescaled to the norm of the steering edit, so the four rules move the
residual stream by comparable amounts. After every edit the last-layer probe reads out the belief at
the measurement position, which shows whether the edit moved the decoded belief separately from
whether it moved the prediction.

### Results

![Edits](results/Qwen3.5-4B/figures/fig6_edits.png)

Figure 6 (left) shows the KL to the donor target against the edited layer for the past-inconsistent
condition, with the interquartile range of the unedited KL as a grey band. The KL after patching
and steering falls as the edited layer increases and reaches its lowest values from about layer 18
onward in every family. Patching is below steering at most layers. Steering at layer 31, the last layer, is less effective than at
layer 30 in Mess3 and Strata. The probe direction and the random direction stay at the unedited
level at every layer. The right column shows one point per measurement position, the KL averaged
over the edited layers of the final third (layers 22 to 31).

| Family | Positions | Unedited | Patch | Steer | Probe direction | Random direction | Patch, random target | Steer, random target |
|---|---|---|---|---|---|---|---|---|
| Mess3 | 30 | 0.414 [0.265, 0.563] | 0.007 [0.006, 0.008] | 0.018 [0.014, 0.023] | 0.398 [0.245, 0.565] | 0.418 [0.263, 0.583] | 0.319 [0.231, 0.412] | 0.357 [0.253, 0.465] |
| Arch | 30 | 0.309 [0.168, 0.474] | 0.008 [0.006, 0.010] | 0.027 [0.017, 0.041] | 0.303 [0.157, 0.463] | 0.314 [0.172, 0.482] | 0.122 [0.080, 0.169] | 0.149 [0.099, 0.208] |
| Wing | 30 | 0.298 [0.128, 0.500] | 0.010 [0.006, 0.015] | 0.015 [0.010, 0.022] | 0.264 [0.123, 0.437] | 0.299 [0.136, 0.507] | 0.133 [0.064, 0.218] | 0.157 [0.080, 0.258] |
| Strata | 30 | 0.318 [0.165, 0.501] | 0.008 [0.006, 0.010] | 0.015 [0.009, 0.023] | 0.278 [0.154, 0.429] | 0.313 [0.165, 0.477] | 0.170 [0.097, 0.251] | 0.179 [0.104, 0.265] |

KL to the donor target in nats, k = 10, past-inconsistent condition, mean over 30 measurement
positions (10 sequences × 3) with a 95 percent bootstrap interval. The random-target columns write a
Dirichlet belief and score the prediction against the donor target.

Patching brings the prediction to 0.007 to 0.010 nats from the donor target, against 0.30 to 0.41
nats without an edit, a reduction by a factor of 30 to 60. Steering reaches 0.015 to 0.027 nats.
The intervals of patching and steering do not overlap with the unedited intervals in any family.
The random-target control also moves the prediction, and its KL to the donor target (0.12 to 0.36
nats) lies between the unedited value and the value of the donor edit. The specific target belief
therefore accounts for most of the reduction. In Arch, Wing, and Strata a part of 0.1 to 0.2 nats
follows from any edit that replaces the belief.

### Edit direction

![Edit directions](results/Qwen3.5-4B/figures/fig7_directions.png)

Figure 7 plots, for each measurement position, the L1 distance between the last-layer readout and
the donor target against the KL of the prediction to the donor target. Two beliefs on the simplex
are at most 2 apart in L1 (dotted line).

| Family | Readout to target, patch | Readout to target, probe direction | Readout to target, unedited | KL to target, patch (nats) | KL to target, probe direction (nats) | KL to target, unedited (nats) |
|---|---|---|---|---|---|---|
| Mess3 | 0.18 [0.15, 0.21] | 12.5 [8.5, 16.3] | 1.17 [0.77, 1.58] | 0.007 | 0.398 | 0.414 |
| Arch | 0.58 [0.49, 0.67] | 29.9 [23.4, 36.7] | 2.48 [1.79, 3.28] | 0.008 | 0.303 | 0.309 |
| Wing | 0.06 [0.05, 0.07] | 8.8 [5.8, 12.1] | 1.00 [0.62, 1.41] | 0.010 | 0.264 | 0.298 |
| Strata | 0.12 [0.10, 0.14] | 12.7 [10.2, 15.2] | 1.51 [1.01, 2.09] | 0.008 | 0.278 | 0.318 |

L1 distance of the last-layer probe readout from the donor target and KL to the donor target,
edits in layers 22 to 31, mean over 30 positions with a 95 percent bootstrap interval.

Patching and steering move the readout close to the target and move the prediction with the
readout, so the points of these rules lie at the lower left of each panel. The probe-direction edit
moves the readout past the target and off the simplex, to an L1 distance of 9 to 30, and the
prediction stays at the unedited prediction. The random-direction edit leaves both the readout and
the prediction at their unedited values. The last-layer probe therefore reads a direction of the
residual stream that the model does not use to predict the next letter, at least for edits of this
norm. The embedding, the regression from belief to activations, follows the directions along which
the activations vary with the belief, and the prediction follows an edit along those directions.
The probe-direction edit overshoots the readout by a factor of 10 or more, and an edit scaled to
place the readout exactly at the target was not run.

## 10. Summary

| Claim of the paper | Criterion of this reproduction | Result |
|---|---|---|
| C1. The in-context prediction is closer to the true next-letter probabilities than the 1-HMM baseline in all four families | Mean KL of the model below the 1-HMM KL in every family, 10 sequences | Met. The model KL is below the 1-HMM KL for all 40 HMMs. On the representative HMMs the factor is 4.6 to 9.8, and the median matched order per family is 3.5 to 4.2 letters over all 40 HMMs |
| C2. The belief is linearly decodable with high R² at the peak layer, far above the controls | Median peak R² over the 10 parametrizations under the random split within 0.03 of the paper value, and control R² below 0.1 | Met for all four families (differences of 0.000 to −0.019, Section 8). The contiguous and held-out-sequence medians also lie within 0.01 of the paper. All null values are below zero. The representative Arch HMM alone gives 0.816 against 0.908 |
| C3. Patching and steering in the final third of the layers move the prediction toward the injected belief, and the random control does not | KL to the target below the KL to the true belief at k = 10 in the past-inconsistent condition, and no such drop for the random control | Met for the past conditions (patch 0.008 against 0.313 nats, 120 positions). The random control shows a smaller drop under patching (0.186 against 0.220 nats) and none under steering (0.210 against 0.211 nats) |

Under the blocked split, which removes the near copies of each test position from the training set,
the median peak R² over the 10 parametrizations stays within 0.01 of the random split for Mess3,
Wing, and Strata, and drops from 0.889 to 0.845 for Arch. The blocked R² of every one of the 40 HMMs
lies above the largest circular-shift null value of any HMM. For Wing and Strata the probe R² is above the R² of the belief of an ideal observer
with the model's own memory k*. For Mess3 most of the R² is available from the last four letters,
and for Arch the probe and the k*-HMM belief have overlapping intervals. Edits along the embedding
of the belief move the prediction to the injected belief, and edits along the probe direction move
the readout without moving the prediction.

| Limit | Consequence |
|---|---|
| Edits and geometry on one parametrization per family | The edits (30 positions per family) and the figures of Sections 3 to 7 use the representative HMM, and for Arch this HMM has the lowest R² of its family |
| One model, Qwen3.5-4B | The matched orders of the paper are reported for Qwen3.5-9B and are not compared |
| Ordinary least squares with 2,560 inputs and 1,000 training positions | The probe interpolates the training positions, and its null R² lies far below zero. Null values are comparable with the model values only under the same split and layer |
| k-HMM beliefs enter without a fit | The comparison with the k-HMM belief bounds what the last k letters determine and does not identify which letters the model uses |
| Three measurement positions per sequence for the edits | 30 positions per family, and the three positions of one sequence share the fitted maps |
| Probe-direction edits at the norm of the steering edit | The readout overshoots the target, and the result holds for edits of that size |
