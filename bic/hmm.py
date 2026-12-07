"""Hidden Markov models, belief states, and next-token probabilities.

The four HMM families and their parametrizations follow Balcells et al. (2026), Section 2.1 and
Appendix D. A family is given as a list of per-token transition matrices T^(x), with entry (i, j)
equal to the joint probability of emitting token x and moving from hidden state i to hidden state j.

Conventions:
    T        array of shape (n_tokens, n_states, n_states)
    belief   posterior over hidden states after the tokens seen so far, shape (n_states,)
    M        emission matrix, M[i, x] = sum_j T^(x)[i, j], so that the next-token
             probabilities (NTP) of a belief b are b @ M
"""
from __future__ import annotations

import numpy as np


def mess3(alpha: float, x: float) -> np.ndarray:
    """Mess3: three states and three tokens. x is the probability of moving to each other state,
    and alpha is the probability that the emitted token names the state that is reached."""
    b = (1 - alpha) / 2
    y = 1 - 2 * x
    ay, bx, by, ax = alpha * y, b * x, b * y, alpha * x
    return np.array([
        [[ay, bx, bx], [ax, by, bx], [ax, bx, by]],
        [[by, ax, bx], [bx, ay, bx], [bx, ax, by]],
        [[by, bx, ax], [bx, by, ax], [bx, bx, ay]],
    ])


def arch(alpha: float) -> np.ndarray:
    """Arch: four states and three tokens. alpha is the probability of remaining in the current
    state. The emission matrix has one kernel direction."""
    b = (1 - alpha) / 3
    return np.array([
        [[0.8 * alpha, 0, 0, 0], [0, 0.2 * alpha, 0, 0], [0, 0, 0.4 * alpha, 0], [0, 0, 0, 0.6 * alpha]],
        [[0, 0, 0, 0], [0, 0.4 * alpha, 0, 0.4 * b], [0, 0, 0.3 * alpha, 0], [0, 0, 0, 0.16 * alpha]],
        [[0.2 * alpha, b, b, b], [b, 0.4 * alpha, b, 0.6 * b], [b, b, 0.3 * alpha, b], [b, b, b, 0.24 * alpha]],
    ])


def wing(alpha: float, x: float) -> np.ndarray:
    """Wing: three states and two tokens. alpha is the probability of remaining in the current state."""
    b = (1 - alpha) / 2
    return np.array([
        [[0, b, 0], [0, x * alpha, 0.5 * b], [b, 0, 0]],
        [[alpha, 0, b], [b, (1 - x) * alpha, 0.5 * b], [0, b, alpha]],
    ])


def strata(alpha: float, t0: float, t1: float) -> np.ndarray:
    """Strata: three states and two tokens. alpha is the probability of remaining in the current state."""
    b = (1 - alpha) / 2
    return np.array([
        [[t0 * alpha, 0, 0], [0, t1 * alpha, 0], [0, 0, 0]],
        [[(1 - t0) * alpha, b, b], [b, (1 - t1) * alpha, b], [b, b, alpha]],
    ])


def stationary(T: np.ndarray) -> np.ndarray:
    """Stationary distribution of the hidden states: the left eigenvector of sum_x T^(x) with
    eigenvalue one, normalized to sum to one."""
    vals, vecs = np.linalg.eig(T.sum(axis=0).T)
    v = np.real(vecs[:, int(np.argmin(np.abs(vals - 1.0)))])
    return v / v.sum()


def emission_matrix(T: np.ndarray) -> np.ndarray:
    """M[i, x] = sum_j T^(x)[i, j]."""
    return T.sum(axis=2).T


def sample(T: np.ndarray, n: int, seed: int, return_states: bool = False):
    """A token sequence of length n. The first state is drawn from the stationary distribution, then
    each step draws a token from the current state and the next state given that token. With
    return_states, also the hidden state in which each token was emitted (same random draws)."""
    rng = np.random.default_rng(seed)
    n_tokens, n_states, _ = T.shape
    flat = T.transpose(1, 0, 2).reshape(n_states, n_tokens * n_states)
    flat = flat / flat.sum(axis=1, keepdims=True)
    state = rng.choice(n_states, p=stationary(T))
    draws = rng.random(n)
    cum = np.cumsum(flat, axis=1)
    tokens = np.empty(n, dtype=np.int64)
    states = np.empty(n, dtype=np.int64)
    for t in range(n):
        states[t] = state
        idx = min(int(np.searchsorted(cum[state], draws[t], side="right")), flat.shape[1] - 1)
        tokens[t], state = divmod(idx, n_states)
    return (tokens, states) if return_states else tokens


def beliefs(T: np.ndarray, tokens: np.ndarray, prior: np.ndarray | None = None) -> np.ndarray:
    """Belief after each token: beliefs[t] is the posterior after tokens[0..t] (Bayes update
    b <- b T^(x) / |b T^(x)|), starting from `prior` (the stationary distribution by default)."""
    b = stationary(T) if prior is None else np.asarray(prior, dtype=np.float64).copy()
    out = np.empty((len(tokens), T.shape[1]))
    for t, x in enumerate(tokens):
        b = b @ T[x]
        b = b / b.sum()
        out[t] = b
    return out


def suffix_beliefs(T: np.ndarray, tokens: np.ndarray, positions: np.ndarray, k: int) -> np.ndarray:
    """Belief of the k-HMM baseline: the posterior after only the last k tokens ending at each
    position, from the stationary prior. k = 0 returns the stationary distribution."""
    pi = stationary(T)
    out = np.empty((len(positions), T.shape[1]))
    for r, t in enumerate(positions):
        b = pi.copy()
        for x in tokens[max(0, t - k + 1): t + 1] if k > 0 else ():
            b = b @ T[x]
            b = b / b.sum()
        out[r] = b
    return out


def kl(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """KL(p || q) along the last axis."""
    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)
    return (p * (np.log(p) - np.log(q))).sum(axis=-1)
