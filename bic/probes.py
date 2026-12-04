"""Linear probes fit by ordinary least squares with a bias term (Balcells et al. 2026, Section 5.1),
the affine embedding from beliefs to activations (Section 6.1), and the coefficient of determination."""
from __future__ import annotations

import numpy as np
import torch


def split(n: int, train_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Seeded random split of n positions into training and test indices."""
    perm = np.random.default_rng(seed).permutation(n)
    k = int(round(n * train_frac))
    return perm[:k], perm[k:]


def _aug(X: torch.Tensor) -> torch.Tensor:
    return torch.cat([X, torch.ones(X.shape[0], 1, device=X.device, dtype=X.dtype)], dim=1)


def fit(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Least-squares weights W, with the bias as the last row, so that [X 1] W approximates Y."""
    return torch.linalg.pinv(_aug(X.double())) @ Y.double()


def predict(X: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    return _aug(X.double()) @ W


def r2(Y: torch.Tensor, Y_hat: torch.Tensor) -> float:
    """Coefficient of determination pooled over output dimensions."""
    Y, Y_hat = Y.double(), Y_hat.double()
    ss_res = ((Y - Y_hat) ** 2).sum()
    ss_tot = ((Y - Y.mean(dim=0)) ** 2).sum()
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def probe_r2(X: torch.Tensor, Y: torch.Tensor, tr: np.ndarray, te: np.ndarray) -> float:
    """Held-out R² of a probe from X to Y trained on rows tr and scored on rows te."""
    W = fit(X[tr], Y[tr])
    return r2(Y[te], predict(X[te], W))


def controls(beliefs: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """The two control targets of Section 5.1: the beliefs in shuffled order, and beliefs drawn
    from a symmetric Dirichlet distribution."""
    rng = np.random.default_rng(seed + 12345)
    return {
        "shuffled": beliefs[rng.permutation(len(beliefs))],
        "dirichlet": rng.dirichlet(np.ones(beliefs.shape[1]), size=len(beliefs)),
    }
