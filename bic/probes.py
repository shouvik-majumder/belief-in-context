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
    """Minimum-norm least-squares weights W, with the bias as the last row, so that [X 1] W
    approximates Y. The pseudo-inverse is computed through the smaller of the two Gram matrices,
    pinv(A) = A^T pinv(A A^T) = pinv(A^T A) A^T, which gives the same W as pinv(A) and needs an
    eigendecomposition of size min(n, d + 1) only."""
    A, Y = _aug(X.double()), Y.double()
    if A.shape[0] <= A.shape[1]:
        return A.T @ (torch.linalg.pinv(A @ A.T, rtol=1e-12, hermitian=True) @ Y)
    return torch.linalg.pinv(A.T @ A, rtol=1e-12, hermitian=True) @ (A.T @ Y)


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


def blocked_folds(n: int, n_folds: int = 5, gap: int = 100) -> list[tuple[np.ndarray, np.ndarray]]:
    """Blocked cross-validation for positions in one sequence. The window is cut into n_folds
    contiguous blocks. Each fold trains on one block and tests on the other positions, leaving out
    `gap` positions on each side of the training block. Beliefs at neighbouring positions are
    strongly correlated, so a random split places near-copies of test rows in the training set and
    can overstate R². The gap removes those neighbours."""
    edges = np.linspace(0, n, n_folds + 1).astype(int)
    idx = np.arange(n)
    folds = []
    for a, b in zip(edges[:-1], edges[1:]):
        tr = idx[a:b]
        te = idx[(idx < a - gap) | (idx >= b + gap)]
        folds.append((tr, te))
    return folds


def blocked_r2(X: torch.Tensor, Y: torch.Tensor, folds) -> tuple[float, torch.Tensor]:
    """Mean held-out R² over the blocked folds, and the out-of-fold prediction for every position
    (the mean over the folds in which the position is a test row)."""
    scores = []
    acc = torch.zeros_like(Y, dtype=torch.float64)
    cnt = torch.zeros(Y.shape[0], 1, dtype=torch.float64, device=Y.device)
    for tr, te in folds:
        W = fit(X[tr], Y[tr])
        P = predict(X[te], W)
        scores.append(r2(Y[te], P))
        acc[te] += P
        cnt[te] += 1
    return float(np.mean(scores)), acc / cnt.clamp_min(1)


def circular_shifts(n: int, n_shifts: int, min_shift: int, seed: int) -> np.ndarray:
    """Offsets for the circular-shift null. Shifting the beliefs against the activations by at
    least `min_shift` positions keeps the autocorrelation of both series and breaks their
    alignment, so the blocked R² under a shift estimates what a probe reaches by chance on data
    with the same temporal structure."""
    rng = np.random.default_rng(seed + 777)
    return rng.integers(min_shift, n - min_shift, size=n_shifts)
