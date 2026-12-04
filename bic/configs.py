"""The 40 HMMs of Balcells et al. (2026), Table 1: four families with ten parametrizations each,
the token letters of each family, and the representative parametrization shown in the main text."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import hmm


@dataclass(frozen=True)
class Family:
    name: str
    build: callable
    params: tuple
    letters: tuple
    representative: tuple

    def label(self, p: tuple) -> str:
        return ", ".join(f"{v:g}" for v in p)

    def matrices(self, p: tuple) -> np.ndarray:
        return self.build(*p)


_grid = tuple(round(a, 2) for a in np.arange(0.90, 1.00, 0.01))

FAMILIES = {
    "Mess3": Family("Mess3", hmm.mess3,
                    ((0.005, 0.01), (0.005, 0.02), (0.01, 0.02), (0.05, 0.02), (0.10, 0.02),
                     (0.60, 0.02), (0.70, 0.02), (0.80, 0.02), (0.85, 0.02), (0.90, 0.02)),
                    ("F", "Q", "V"), (0.01, 0.02)),
    "Arch": Family("Arch", hmm.arch, tuple((a,) for a in _grid), ("F", "Q", "V"), (0.99,)),
    "Wing": Family("Wing", hmm.wing, tuple((a, 0.4) for a in _grid), ("F", "Q"), (0.98, 0.4)),
    "Strata": Family("Strata", hmm.strata, tuple((a, 0.38, 0.54) for a in _grid), ("F", "Q"), (0.97, 0.38, 0.54)),
}

# Sequence layout of the paper (Section 3 and Section 5.1): 20,000 tokens per sequence, analysis on
# positions 15,000 to 19,999, probes trained on a seeded random 20 percent of that window.
SEQ_LEN = 20_000
WINDOW_START = 15_000
TRAIN_FRAC = 0.2
N_SEEDS = 10

# Median peak probe R² for Qwen3.5-4B, random split, over the ten parametrizations of each family
# (Balcells et al. 2026, Table 3). Contiguous-split and held-out-sequence values in the same order.
PAPER_R2_QWEN35_4B = {
    "Mess3": (0.987, 0.982, 0.977),
    "Arch": (0.908, 0.848, 0.831),
    "Wing": (0.993, 0.987, 0.986),
    "Strata": (0.995, 0.989, 0.982),
}
