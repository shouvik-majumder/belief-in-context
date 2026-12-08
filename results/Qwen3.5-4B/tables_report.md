# Report tables for Qwen/Qwen3.5-4B

## Prediction

Per-sequence mean KL in nats, mean over sequences with a 95 percent bootstrap interval. Fraction: share of tokens at which the KL of the model is below that of the 1-HMM baseline.

| Family | Sequences | KL model | KL 1-HMM | KL 4-HMM | KL 12-HMM | Tokens with model below 1-HMM | k* (median) |
|---|---|---|---|---|---|---|---|
| Mess3 | 10 | 0.0179 [0.0171, 0.0189] | 0.1753 [0.1744, 0.1762] | 0.0201 [0.0195, 0.0207] | 0.0001 [0.0000, 0.0001] | 0.956 | 4.26 |
| Arch | 10 | 0.0172 [0.0164, 0.0179] | 0.0791 [0.0743, 0.0845] | 0.0404 [0.0392, 0.0416] | 0.0113 [0.0108, 0.0118] | 0.709 | 9.03 |
| Wing | 10 | 0.0095 [0.0088, 0.0102] | 0.0789 [0.0769, 0.0811] | 0.0209 [0.0199, 0.0219] | 0.0007 [0.0006, 0.0008] | 0.842 | 5.72 |
| Strata | 10 | 0.0136 [0.0124, 0.0148] | 0.0775 [0.0747, 0.0798] | 0.0209 [0.0203, 0.0215] | 0.0004 [0.0004, 0.0005] | 0.691 | 4.81 |

## Probes

R² of the belief probe on held-out positions. Model rows: the value at the peak layer of the blocked split for each sequence, mean over sequences with a 95 percent bootstrap interval. Null rows: the same probe at the same layer fit to targets that carry no aligned information. Reference rows: the R² of the k-HMM belief itself, the part of the belief fixed by the last k letters.

| Family | Blocked (headline) | Random (paper split) | Paper, random | Contiguous | Held-out sequence | Circular-shift null, 95th percentile | Shuffled null | Dirichlet null | 1-HMM belief | 4-HMM belief | k*-HMM belief |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Mess3 | 0.978 [0.977, 0.979] | 0.983 [0.981, 0.984] | 0.987 | 0.977 [0.976, 0.979] | 0.958 [0.939, 0.974] | -1.248 (n = 200) | -4.541 [-5.252, -3.901] | -4.408 [-5.047, -3.818] | 0.289 [0.287, 0.290] | 0.923 [0.920, 0.926] | 0.932 [0.927, 0.935] |
| Arch | 0.626 [0.563, 0.673] | 0.816 [0.802, 0.832] | 0.908 | 0.659 [0.604, 0.708] | 0.588 [0.537, 0.628] | -0.907 (n = 200) | -4.112 [-4.533, -3.674] | -4.105 [-4.507, -3.702] | 0.085 [0.071, 0.099] | 0.344 [0.317, 0.372] | 0.606 [0.582, 0.630] |
| Wing | 0.979 [0.976, 0.981] | 0.991 [0.990, 0.992] | 0.993 | 0.980 [0.977, 0.983] | 0.938 [0.849, 0.983] | -2.556 (n = 200) | -35.858 [-43.238, -29.255] | -38.414 [-47.794, -30.534] | 0.316 [0.306, 0.325] | 0.763 [0.750, 0.775] | 0.823 [0.805, 0.839] |
| Strata | 0.968 [0.966, 0.970] | 0.976 [0.973, 0.979] | 0.995 | 0.970 [0.966, 0.972] | 0.947 [0.922, 0.963] | -2.536 (n = 200) | -729.015 [-962.424, -462.981] | -703.705 [-937.931, -439.226] | 0.253 [0.242, 0.261] | 0.754 [0.741, 0.766] | 0.814 [0.803, 0.824] |

Layer 0, mean over sequences of the representative HMM:

| family   |   r2_random |   r2_blocked |   r2_contiguous |
|:---------|------------:|-------------:|----------------:|
| Arch     |       0.688 |       -3.618 |          -4.822 |
| Mess3    |       0.974 |        0.796 |           0.721 |
| Strata   |       0.95  |       -0.113 |          -0.765 |
| Wing     |       0.929 |       -1.358 |          -3.329 |

## All parametrizations

One value per HMM: the R² of each layer averaged over its 10 sequences, then the maximum over layers. Median over the 10 parametrizations of each family, with the range in brackets. Paper: Table 3, Qwen3.5-4B, medians over the same 10 parametrizations. Circular-shift null: the largest of the 200 null values of each HMM.

| Family | HMMs | Random | Paper | Contiguous | Paper | Held-out sequence | Paper | Blocked | Circular-shift null, largest | KL model (nats) | KL 1-HMM (nats) | k* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Mess3 | 10 | 0.984 [0.937, 0.996] | 0.987 | 0.979 [0.920, 0.995] | 0.982 | 0.976 [0.899, 0.995] | 0.977 | 0.979 [0.918, 0.995] | -1.15 [-31.90, -0.83] | 0.0181 [0.0173, 0.0230] | 0.1197 [0.0500, 0.2389] | 4.2 [2.5, 4.8] |
| Arch | 10 | 0.889 [0.827, 0.923] | 0.908 | 0.841 [0.647, 0.893] | 0.848 | 0.833 [0.635, 0.897] | 0.831 | 0.845 [0.599, 0.902] | -1.08 [-1.65, -0.80] | 0.0145 [0.0138, 0.0172] | 0.0413 [0.0260, 0.0791] | 3.6 [2.2, 9.0] |
| Wing | 10 | 0.993 [0.992, 0.996] | 0.993 | 0.986 [0.962, 0.994] | 0.987 | 0.986 [0.980, 0.994] | 0.986 | 0.986 [0.964, 0.995] | -2.24 [-8.24, -1.95] | 0.0117 [0.0073, 0.0126] | 0.0442 [0.0220, 0.1020] | 3.5 [1.9, 7.4] |
| Strata | 10 | 0.995 [0.960, 0.999] | 0.995 | 0.987 [0.835, 0.997] | 0.989 | 0.984 [0.898, 0.995] | 0.982 | 0.988 [0.862, 0.998] | -9.11 [-11.20, -1.38] | 0.0151 [0.0130, 0.0167] | 0.0537 [0.0303, 0.1074] | 3.6 [1.9, 6.5] |

## Edits (k = 10, final third of layers)

KL in nats from the target belief's next-token probabilities to the prediction after the edit, averaged over the final third of the edited layers for each measurement position, then mean over positions with a 95 percent bootstrap interval. The unedited row is the KL from the same target to the prediction without an edit.

| Family | Positions | Unedited | Patch | Steer | Probe direction | Random direction | Patch, random target | Steer, random target | Unedited, random target |
|---|---|---|---|---|---|---|---|---|---|
| Mess3 | 30 | 0.414 [0.260, 0.571] | 0.007 [0.006, 0.008] | 0.018 [0.014, 0.023] | 0.398 [0.244, 0.559] | 0.418 [0.266, 0.584] | 0.319 [0.233, 0.412] | 0.357 [0.252, 0.464] | 0.414 [0.255, 0.568] |
| Arch | 30 | 0.309 [0.167, 0.475] | 0.008 [0.006, 0.010] | 0.027 [0.017, 0.041] | 0.303 [0.155, 0.464] | 0.314 [0.174, 0.482] | 0.122 [0.081, 0.168] | 0.149 [0.098, 0.211] | 0.309 [0.175, 0.470] |
| Wing | 30 | 0.298 [0.127, 0.503] | 0.010 [0.006, 0.014] | 0.015 [0.010, 0.022] | 0.264 [0.124, 0.437] | 0.299 [0.138, 0.501] | 0.133 [0.065, 0.216] | 0.157 [0.079, 0.258] | 0.298 [0.131, 0.500] |
| Strata | 30 | 0.318 [0.165, 0.498] | 0.008 [0.006, 0.010] | 0.015 [0.008, 0.023] | 0.278 [0.151, 0.427] | 0.313 [0.165, 0.478] | 0.170 [0.101, 0.249] | 0.179 [0.104, 0.263] | 0.318 [0.165, 0.491] |

## Edit directions

L1 distance between the belief read out by the last-layer probe and the target belief, after an edit in the final third of layers, and the KL of the prediction to the target. Mean over positions with a 95 percent bootstrap interval, past-inconsistent targets.

| Family | Rule | Readout to target (L1) | KL to target (nats) |
|---|---|---|---|
| Mess3 | patch | 0.177 [0.148, 0.210] | 0.007 [0.006, 0.008] |
| Mess3 | steer | 0.227 [0.174, 0.283] | 0.018 [0.014, 0.023] |
| Mess3 | probe_dir | 12.505 [8.625, 16.378] | 0.398 [0.258, 0.558] |
| Mess3 | random_dir | 1.185 [0.820, 1.550] | 0.418 [0.259, 0.579] |
| Mess3 | none | 1.172 [0.791, 1.591] | 0.414 [0.259, 0.581] |
| Arch | patch | 0.575 [0.490, 0.669] | 0.008 [0.006, 0.010] |
| Arch | steer | 0.635 [0.543, 0.741] | 0.027 [0.017, 0.041] |
| Arch | probe_dir | 29.915 [23.409, 36.386] | 0.303 [0.164, 0.458] |
| Arch | random_dir | 2.691 [2.071, 3.292] | 0.314 [0.168, 0.483] |
| Arch | none | 2.479 [1.776, 3.259] | 0.309 [0.172, 0.481] |
| Wing | patch | 0.061 [0.049, 0.074] | 0.010 [0.006, 0.015] |
| Wing | steer | 0.149 [0.097, 0.215] | 0.015 [0.010, 0.022] |
| Wing | probe_dir | 8.846 [5.792, 12.029] | 0.264 [0.114, 0.438] |
| Wing | random_dir | 0.873 [0.620, 1.171] | 0.299 [0.128, 0.490] |
| Wing | none | 0.995 [0.624, 1.410] | 0.298 [0.140, 0.500] |
| Strata | patch | 0.122 [0.102, 0.143] | 0.008 [0.006, 0.010] |
| Strata | steer | 0.211 [0.171, 0.259] | 0.015 [0.009, 0.023] |
| Strata | probe_dir | 12.736 [10.174, 15.152] | 0.278 [0.147, 0.427] |
| Strata | random_dir | 1.252 [0.952, 1.553] | 0.313 [0.167, 0.479] |
| Strata | none | 1.507 [1.020, 2.091] | 0.318 [0.163, 0.494] |
