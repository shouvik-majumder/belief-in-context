"""Patching and steering of the belief subspace (Balcells et al. 2026, Section 6.1 and 6.2 (b)).

For one sequence and one layer l, two affine maps are fit by least squares on the training
positions of the analysis window:

    encoder   enc_l: activation -> belief   (the probe)
    embedding emb_l: belief -> activation   (the regression in the other direction)

At the last k positions before the measurement position N, the residual stream h is changed to

    patch:  h <- emb_l(b_target)
    steer:  h <- h + emb_l(b_target) - emb_l(b_true)

and the model's prediction at N is compared with the next-token probabilities (NTP) of the target
belief and of the true belief. The target beliefs are

    past_consistent    the true belief at N - k, updated over the donor sequence's last k tokens
    past_inconsistent  the donor sequence's own beliefs at the same positions
    random             draws from a symmetric Dirichlet distribution, scored against the
                       past-inconsistent target

The donor is the sequence with the next seed. Balcells et al. use one measurement position per sequence,
and scripts/02_intervene.py uses three by default. The extension of this repository adds two edit rules at the norm of the steering edit:

    probe_dir  the same change of decoded belief, applied along the rows of the pseudo-inverse of
               the encoder (the minimum-norm edit that moves the probe readout), rescaled to the
               norm of the steering edit
    random_dir a random direction at the norm of the steering edit
"""
from __future__ import annotations

import numpy as np
import torch

from . import hmm
from .probes import fit, predict

CONDITIONS = ("past_consistent", "past_inconsistent", "random")


def targets(T: np.ndarray, beliefs: np.ndarray, donor_tokens: np.ndarray, donor_beliefs: np.ndarray,
            i: int, k: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Target beliefs at positions i - k + 1 .. i for each condition, each of shape (k, n_states)."""
    return {
        "past_consistent": hmm.beliefs(T, donor_tokens[i - k + 1: i + 1], prior=beliefs[i - k]),
        "past_inconsistent": donor_beliefs[i - k + 1: i + 1],
        "random": rng.dirichlet(np.ones(T.shape[1]), size=k),
    }


class LayerMaps:
    """Encoder and embedding of one layer, fit on the training rows of the analysis window."""

    def __init__(self, X: torch.Tensor, B: torch.Tensor):
        self.enc = fit(X, B)
        self.emb = fit(B, X)
        A = self.enc[:-1]                      # (d, n_states) linear part of the encoder
        self.enc_pinv = torch.linalg.pinv(A)   # (n_states, d)

    def embed(self, b: torch.Tensor) -> torch.Tensor:
        return predict(b, self.emb).float()

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        return predict(h, self.enc).float()

    def edit(self, rule: str, h: torch.Tensor, b_target: torch.Tensor, b_true: torch.Tensor,
             rng: np.random.Generator) -> torch.Tensor:
        """New residual stream at the edited rows for one edit rule."""
        if rule == "patch":
            return self.embed(b_target)
        steer = self.embed(b_target) - self.embed(b_true)
        if rule == "steer":
            return h + steer
        norm = steer.norm(dim=1, keepdim=True)
        if rule == "probe_dir":
            d = ((b_target - b_true).double() @ self.enc_pinv).float()
        elif rule == "random_dir":
            d = torch.as_tensor(rng.standard_normal(h.shape), device=h.device, dtype=torch.float32)
        else:
            raise ValueError(rule)
        return h + d / d.norm(dim=1, keepdim=True).clamp_min(1e-12) * norm
