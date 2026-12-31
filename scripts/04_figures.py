"""Figures and tables of the report (REPORT.md), from the outputs of 01_collect.py and 02_intervene.py.

    fig1_processes      the four HMMs: transition and emission probabilities, an example stretch
                        of tokens with the hidden state and the belief, and the set of beliefs
    fig2_prediction     the model's next-token probabilities against the true ones, and the
                        per-token KL of the model against the k-HMM baselines
    fig3_probes         probe R² by layer and per sequence, next to the null distributions
    fig4_geometry       true beliefs, decoded beliefs, and the top principal components of the
                        activations at the peak layer
    fig5_layers         decoded beliefs at six layers
    fig6_edits          patching and steering: KL to the target belief by layer and per
                        measurement position, next to the unedited prediction and the random target
    fig7_directions     the edit-direction comparison: probe readout and prediction after each edit

Tables: results/<model>/tables_report.md. Every summary number is given with the number of
sequences or positions behind it and a 95 percent bootstrap interval over sequences.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bic import configs, hmm  # noqa: E402

FAMS = ["Mess3", "Arch", "Wing", "Strata"]
STATE_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
MODEL = "#257de0"
ALT = "#f47230"
NULL = "#9c9c9c"
INK = "#191919"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "axes.titleweight": "regular", "axes.labelcolor": INK,
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.edgecolor": "#bbbbbb",
                     "legend.frameon": False, "figure.dpi": 150})
RNG = np.random.default_rng(0)


def matched_order(row: pd.Series) -> float:
    """The order k at which the KL of the k-HMM baseline reaches the KL of the model, by linear
    interpolation between integer values of k. Infinite when no k up to 12 reaches it."""
    ks = np.arange(13)
    ref = np.array([row[f"kl_{k}hmm"] for k in ks])
    below = np.flatnonzero(ref <= row["kl_model"])
    if len(below) == 0:
        return float("inf")
    j = below[0]
    if j == 0:
        return 0.0
    return float(j - 1 + (ref[j - 1] - row["kl_model"]) / (ref[j - 1] - ref[j]))


# ---------------------------------------------------------------- helpers
def tag(fam, p) -> str:
    return f"{fam.name}_{fam.label(p).replace(', ', '-')}"


def simplex_xy(B: np.ndarray) -> np.ndarray:
    """2D coordinates of beliefs. Three states: the equilateral triangle. Four states: the
    orthographic view of the regular tetrahedron along the axis through the midpoints of two
    opposite edges, which is a square with the states at the corners."""
    if B.shape[1] == 3:
        V = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
    else:
        V = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    return B @ V


def simplex_frame(ax, n: int, labels=None, fontsize=8):
    V = simplex_xy(np.eye(n))
    ax.plot(*np.vstack([V, V[:1]]).T, color="#bbbbbb", lw=0.8, zorder=0)
    if n == 4:
        ax.plot(*V[[0, 2]].T, color="#dddddd", lw=0.6, zorder=0)
        ax.plot(*V[[1, 3]].T, color="#dddddd", lw=0.6, zorder=0)
    c = V.mean(axis=0)
    for i, v in enumerate(V):
        d = (v - c) / np.linalg.norm(v - c)
        ax.text(*(v + 0.07 * d), labels[i] if labels else f"s{i}", ha="center", va="center",
                color=STATE_COLORS[i], fontsize=fontsize)
    ax.set_aspect("equal")
    ax.axis("off")


def belief_colors(B: np.ndarray) -> np.ndarray:
    C = np.array([to_rgb(c) for c in STATE_COLORS[:B.shape[1]]])
    return np.clip(np.nan_to_num(B) @ C, 0, 1)


def strip(ax, groups, labels, colors, log=False, violin=True, s=6, alpha=0.6, label_medians=False, floor=None):
    """Violin (when a group has more than 5 values) with every value drawn as a jittered point,
    and the median as a black tick."""
    for i, (g, c) in enumerate(zip(groups, colors)):
        g = np.asarray(g, float)
        g = g[np.isfinite(g)]
        if len(g) == 0:
            continue
        v = np.log10(g) if log else g
        med = np.median(v)
        if floor is not None and (v < floor).any():
            below = v < floor
            ax.scatter([i], [floor + 0.08], marker="v", s=22, color=c, zorder=4)
            ax.text(i, floor + 0.3, f"{below.sum()} of {len(v)}" + chr(10) + f"below {floor}", fontsize=5.5,
                    color="#666666", ha="center", va="center")
            v = v[~below]
            if len(v) == 0:
                ax.plot([i - 0.28, i + 0.28], [floor + 0.2] * 2, color=INK, lw=1.2, zorder=4)
                if label_medians:
                    ax.text(i, 1.0, f"{med:.2f}", transform=ax.get_xaxis_transform(), ha="center",
                            va="bottom", fontsize=6.5, color=INK)
                continue
        if violin and len(v) > 5 and np.ptp(v) > 0:
            parts = ax.violinplot(v, positions=[i], widths=0.8, showextrema=False)
            for b in parts["bodies"]:
                b.set_facecolor(c)
                b.set_alpha(0.25)
                b.set_edgecolor("none")
        idx = RNG.choice(len(v), size=min(len(v), 400), replace=False)
        ax.scatter(i + RNG.uniform(-0.18, 0.18, len(idx)), v[idx], s=s, color=c, alpha=alpha,
                   linewidths=0, zorder=3)
        if floor is None or med >= floor:
            ax.plot([i - 0.28, i + 0.28], [med] * 2, color=INK, lw=1.2, zorder=4)
        if label_medians:
            ax.text(i, 1.0, f"{med:.2f}" if abs(med) >= 10 else f"{med:.3f}", transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")


def boot_ci(x, n=2000, stat=np.mean):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    b = [stat(RNG.choice(x, len(x))) for _ in range(n)]
    return stat(x), np.percentile(b, 2.5), np.percentile(b, 97.5)


def fmt_ci(x, digits=3, stat=np.mean):
    m, lo, hi = boot_ci(x, stat=stat)
    return f"{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def load_seq(d: Path, fam, seed: int):
    f = d / "collect" / "seq" / f"{tag(fam, fam.representative)}_s{seed}.npz"
    return np.load(f) if f.exists() else None


# ---------------------------------------------------------------- figure 1
def fig_processes(figs: Path):
    fig, axes = plt.subplots(4, 4, figsize=(13, 12), gridspec_kw=dict(width_ratios=[1, 1, 2.6, 1.3]))
    for r, fname in enumerate(FAMS):
        fam = configs.FAMILIES[fname]
        T = fam.matrices(fam.representative)
        n_s, n_x = T.shape[1], T.shape[0]
        P = T.sum(axis=0)                      # P(next state | state)
        E = hmm.emission_matrix(T)             # P(token | state)
        states = [f"s{i}" for i in range(n_s)]
        for ax, A, xl, title in ((axes[r, 0], P, states, "state transition P(next | current),\nrounded to 3 decimals"),
                                 (axes[r, 1], E, list(fam.letters), "emission P(letter | state),\nrounded to 3 decimals")):
            ax.imshow(A, cmap="Blues", vmin=0, vmax=1)
            for (i, j), v in np.ndenumerate(A):
                txt = "0" if v == 0 else f"{v:.3f}".rstrip("0").rstrip(".")  # three decimals
                ax.text(j, i, txt, ha="center", va="center",
                        fontsize=7, color="white" if v > 0.6 else INK)
            ax.set_xticks(range(A.shape[1]))
            ax.set_xticklabels(xl)
            ax.set_yticks(range(n_s))
            ax.set_yticklabels(states)
            for t, lab in zip(ax.get_yticklabels(), states):
                t.set_color(STATE_COLORS[int(lab[1:])])
            ax.set_title(title, fontsize=8)
            ax.spines[:].set_visible(False)
        axes[r, 0].set_ylabel(f"{fname} {fam.label(fam.representative)}\ncurrent state", fontsize=9)

        tokens, st = hmm.sample(T, configs.SEQ_LEN, 0, return_states=True)
        B = hmm.beliefs(T, tokens)
        n = 60
        sw = np.convolve((np.diff(st[configs.WINDOW_START:]) != 0).astype(float), np.ones(n), "valid")
        a = configs.WINDOW_START + int(np.argmax(sw[:3000]))  # stretch with the most state changes
        ax = axes[r, 2]
        x = np.arange(n)
        ax.stackplot(x, B[a:a + n].T, colors=STATE_COLORS[:n_s], alpha=0.8, step="mid")
        for t in range(n):
            ax.add_patch(plt.Rectangle((t - 0.5, 1.04), 1, 0.08, color=STATE_COLORS[st[a + t]], lw=0,
                                       clip_on=False))
            ax.text(t, 1.19, fam.letters[tokens[a + t]], ha="center", va="center", fontsize=6.5,
                    color=INK, clip_on=False)
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(0, 1)
        ax.set_ylabel("belief P(state | letters so far)")
        ax.set_xlabel(f"position (tokens {a:,} to {a + n - 1:,} of seed 0)")
        ax.text(-0.5, 1.33, "letters (top), true hidden state (bar), belief of the ideal observer (area)",
                fontsize=7, color="#666666", clip_on=False)

        ax = axes[r, 3]
        simplex_frame(ax, n_s)
        W = B[configs.WINDOW_START:]
        xy = simplex_xy(W)
        ax.scatter(*xy.T, s=1.5, c=belief_colors(W), linewidths=0, alpha=0.6)
        ax.set_title(f"all {len(W):,} beliefs of the window", fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "fig1_processes.png", dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def fig_prediction(d: Path, figs: Path, kl: pd.DataFrame, lines: list):
    ks = [1, 2, 4, 8, 12]
    fig, axes = plt.subplots(4, 3, figsize=(13, 11), gridspec_kw=dict(width_ratios=[2.2, 1.6, 0.8]))
    lines += ["## Prediction", "",
              "Per-sequence mean KL in nats, mean over sequences with a 95 percent bootstrap interval. "
              "Fraction: share of tokens at which the KL of the model is below that of the 1-HMM baseline.", "",
              "| Family | Sequences | KL model | KL 1-HMM | KL 4-HMM | KL 12-HMM | Tokens with model below 1-HMM | k* (median) |",
              "|---|---|---|---|---|---|---|---|"]
    for r, fname in enumerate(FAMS):
        fam = configs.FAMILIES[fname]
        z = load_seq(d, fam, 0)
        if z is None:
            continue
        g = kl[(kl.family == fname) & (kl.param == fam.label(fam.representative))]
        ax = axes[r, 0]
        n = 150
        x = np.arange(n)
        j = int(np.argmax(z["p_true"][:n].var(axis=0)))   # the letter whose probability changes most
        ax.plot(x, z["p_true"][:n, j], color=INK, lw=1.2, label="true (ideal observer)")
        ax.plot(x, z["p_model"][:n, j], color=MODEL, lw=1.2, label="model")
        T = fam.matrices(fam.representative)
        M = hmm.emission_matrix(T)
        win = np.arange(int(z["window_start"]), int(z["window_start"]) + n)
        p1 = hmm.suffix_beliefs(T, z["tokens"].astype(int), win, 1) @ M
        ax.plot(x, p1[:, j], color=NULL, lw=1, ls="--", label="1-HMM baseline")
        ax.set_ylim(0, 1)
        ax.set_ylabel(f"{fname}\nP(next letter = {fam.letters[j]})")
        ax.set_xlabel("position in the analysis window, seed 0")
        if r == 0:
            ax.legend(loc="upper right", ncol=3, fontsize=7)

        ax = axes[r, 1]
        per_tok, per_seq = [], []
        for s in range(configs.N_SEEDS):
            zz = load_seq(d, fam, s)
            if zz is None:
                continue
            per_tok.append(np.concatenate([zz["kl_model"][None], zz["kl_khmm"][ks]]))
            per_seq.append(per_tok[-1].mean(axis=1))
        A = np.concatenate(per_tok, axis=1)        # (1 + len(ks), tokens)
        S = np.array(per_seq)                      # (sequences, 1 + len(ks))
        labs = ["model"] + [f"{k}-HMM" for k in ks]
        cols = [MODEL] + [NULL] * len(ks)
        strip(ax, [np.clip(a, 1e-6, None) for a in A], labs, cols, log=True, s=2, alpha=0.25)
        for j in range(S.shape[1]):
            ax.scatter(j + RNG.uniform(-0.1, 0.1, len(S)), np.log10(S[:, j]), s=14, marker="D",
                       facecolor="white", edgecolor=INK, lw=0.7, zorder=5)
        ax.set_ylabel("log10 KL per token (nats)")
        ax.set_title("dots: tokens · diamonds: sequence means", fontsize=7)

        ax = axes[r, 2]
        kstar = g.apply(matched_order, axis=1).values
        strip(ax, [kstar], ["k*"], [MODEL], violin=False, s=14, alpha=0.9)
        ax.set_ylabel("matched order k* (tokens)")
        ax.set_ylim(0, max(13, np.nanmax(kstar) + 1))

        frac = (A[0] < A[1]).mean()
        lines.append(f"| {fname} | {len(S)} | {fmt_ci(S[:, 0], 4)} | {fmt_ci(S[:, 1], 4)} | "
                     f"{fmt_ci(S[:, 3], 4)} | {fmt_ci(S[:, 5], 4)} | {frac:.3f} | {np.median(kstar):.2f} |")
    lines.append("")
    fig.tight_layout()
    fig.savefig(figs / "fig2_prediction.png", dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------- figure 3
def fig_probes(figs: Path, pr: pd.DataFrame, nl: pd.DataFrame, kl: pd.DataFrame, lines: list):
    fig, axes = plt.subplots(4, 2, figsize=(13, 12), gridspec_kw=dict(width_ratios=[1.3, 1.7]))
    lines += ["## Probes", "",
              "R² of the belief probe on held-out positions. Model rows: the value at the peak layer of the "
              "blocked split for each sequence, mean over sequences with a 95 percent bootstrap interval. "
              "Null rows: the same probe at the same layer fit to targets that carry no aligned information. "
              "Reference rows: the R² of the k-HMM belief itself, the part of the belief fixed by the last k "
              "letters.", "",
              "| Family | Blocked (headline) | Random (paper split) | Paper, random | Contiguous | Held-out sequence | "
              "Circular-shift null, 95th percentile | Shuffled null | Dirichlet null | 1-HMM belief | 4-HMM belief | k*-HMM belief |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    mo = matched_order
    for r, fname in enumerate(FAMS):
        fam = configs.FAMILIES[fname]
        lab = fam.label(fam.representative)
        g = pr[(pr.family == fname) & (pr.param == lab)]
        if g.empty:
            continue
        ng = nl[(nl.family == fname) & (nl.param == lab)]
        kg = kl[(kl.family == fname) & (kl.param == lab)]
        ax = axes[r, 0]
        for split, c in (("r2_blocked", MODEL), ("r2_random", ALT)):
            for _, gs in g.groupby("seed"):
                ax.plot(gs.layer, gs[split], color=c, lw=0.5, alpha=0.35)
            m = g.groupby("layer")[split].mean()
            ax.plot(m.index, m.values, color=c, lw=1.8,
                    label="blocked split (5 folds, gap 100)" if split == "r2_blocked" else "random split (paper)")
        for k, ls in ((1, "--"), (4, ":")):
            ax.axhline(kg[f"r2_{k}hmm"].mean(), color=NULL, ls=ls, lw=1, label=f"{k}-HMM belief (no probe)")
        ax.set_ylim(-0.05, 1.02)
        ax.set_xlabel("layer")
        ax.set_ylabel(f"{fname}\nheld-out R²")
        ax.text(0.99, 0.03, f"circular-shift null at the peak layer: median {ng[ng.null == 'circular_shift'].r2_blocked.median():.2f} "
                "(below the axis)", transform=ax.transAxes, ha="right", fontsize=6.5, color="#666666")
        if r == 0:
            ax.legend(fontsize=6.5, loc="center right")

        ax = axes[r, 1]
        peak = g.loc[g.groupby("seed").r2_blocked.idxmax()]
        groups = [peak.r2_blocked, peak.r2_random, peak.r2_contiguous, peak.r2_heldout_seq,
                  ng[ng.null == "circular_shift"].r2_blocked, ng[ng.null == "shuffled"].r2_blocked,
                  ng[ng.null == "dirichlet"].r2_blocked, kg.r2_1hmm, kg.r2_4hmm]
        labs = ["blocked", "random", "contiguous", "held-out seq.", "circular shift", "shuffled", "Dirichlet",
                "1-HMM belief", "4-HMM belief"]
        cols = [MODEL] * 4 + [NULL] * 3 + ["#666666"] * 2
        strip(ax, groups, labs, cols, s=10, alpha=0.7, label_medians=True, floor=-3)
        paper = configs.PAPER_R2_QWEN35_4B[fname][0]
        ax.plot([0.7, 1.3], [paper, paper], color="#ec4647", lw=1.5)
        ax.text(1.33, paper, "paper", color="#ec4647", fontsize=6.5, va="center")
        ax.axvspan(3.5, 6.5, color="#f3f3f3", zorder=0)
        ax.text(5, 0.5, "null distributions", ha="center", fontsize=7, color="#666666")
        ax.set_ylabel("R² at the peak layer")
        ax.set_ylim(-3.05, 1.12)
        cs = ng[ng.null == "circular_shift"].r2_blocked
        # R² of the k-HMM belief at the matched order of each sequence, interpolated between integers.
        kstar_r2 = []
        for _, row in kg.iterrows():
            ks = min(mo(row), 12.0)
            lo = int(np.floor(ks))
            hi = min(lo + 1, 12)
            w = ks - lo
            kstar_r2.append((1 - w) * row[f"r2_{lo}hmm"] + w * row[f"r2_{hi}hmm"])
        lines.append(f"| {fname} | {fmt_ci(peak.r2_blocked)} | {fmt_ci(peak.r2_random)} | {paper:.3f} | "
                     f"{fmt_ci(peak.r2_contiguous)} | {fmt_ci(peak.r2_heldout_seq)} | {np.percentile(cs, 95):.3f} "
                     f"(n = {len(cs)}) | {fmt_ci(ng[ng.null == 'shuffled'].r2_blocked)} | "
                     f"{fmt_ci(ng[ng.null == 'dirichlet'].r2_blocked)} | {fmt_ci(kg.r2_1hmm)} | {fmt_ci(kg.r2_4hmm)} | "
                     f"{fmt_ci(kstar_r2)} |")
    lines.append("")
    # Layer 0 under the two splits, which shows how much the random split gains from neighbouring rows.
    rep = pr.apply(lambda r: r.param == configs.FAMILIES[r.family].label(configs.FAMILIES[r.family].representative), axis=1)
    l0 = pr[(pr.layer == 0) & rep].groupby("family")[["r2_random", "r2_blocked", "r2_contiguous"]].mean()
    lines += ["Layer 0, mean over sequences of the representative HMM:", "",
              l0.round(3).to_markdown(), ""]
    fig.tight_layout()
    fig.savefig(figs / "fig3_probes.png", dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------- figures 4 and 5
def fig_geometry(d: Path, figs: Path, pr: pd.DataFrame):
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    for r, fname in enumerate(FAMS):
        fam = configs.FAMILIES[fname]
        z = load_seq(d, fam, 0)
        if z is None:
            continue
        B = z["beliefs"]
        L = int(z["peak_layer"])
        C = belief_colors(B)
        n_s = B.shape[1]
        g = pr[(pr.family == fname) & (pr.seed == 0) & (pr.layer == L) & (pr.param == fam.label(fam.representative))]
        rb = float(g.r2_blocked.iloc[0]) if len(g) else np.nan
        for ax, Y, title in ((axes[r, 0], B, "true belief"),
                             (axes[r, 1], z["decoded_by_layer"][L].astype(float),
                              f"decoded from layer {L} (held-out, R² {rb:.3f})")):
            simplex_frame(ax, n_s)
            ax.scatter(*simplex_xy(Y).T, s=1.2, c=C, linewidths=0, alpha=0.5)
            ax.set_title(title, fontsize=8, pad=14)
        axes[r, 0].text(-0.15, 0.5, fname, transform=axes[r, 0].transAxes, rotation=90, va="center", fontsize=10)
        P = z["peak_pcs"]
        ev = z["evr"][L]
        for ax, (i, j) in ((axes[r, 2], (0, 1)), (axes[r, 3], (1, 2))):
            ax.scatter(P[:, i], P[:, j], s=1.2, c=C, linewidths=0, alpha=0.5)
            ax.set_xlabel(f"PC{i + 1} ({100 * ev[i]:.1f}%)")
            ax.set_ylabel(f"PC{j + 1} ({100 * ev[j]:.1f}%)")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"activations at layer {L}, coloured by belief", fontsize=8)
        ax = axes[r, 4]
        letters = z["tokens"].astype(int)[int(z["window_start"]):]
        lc = ["#191919", "#ec4647", "#f2a600"]
        for x in range(len(fam.letters)):
            m = letters == x
            ax.scatter(P[m, 0], P[m, 1], s=1.2, color=lc[x], linewidths=0, alpha=0.5,
                       label=f"current letter {fam.letters[x]}")
        ax.set_xlabel(f"PC1 ({100 * ev[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({100 * ev[1]:.1f}%)")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("same, coloured by the current letter", fontsize=8)
        ax.legend(fontsize=6, markerscale=5, loc="best")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.text(0.5, 0.005, "Columns 1 to 4: colour of a point = its true belief (mixture of the state colours). "
             "Seed 0 of the representative HMM, 5,000 positions.", ha="center", fontsize=8, color="#666666")
    fig.savefig(figs / "fig4_geometry.png", dpi=170)
    plt.close(fig)

    show = [0, 2, 8, 16, 24, 31]
    fig, axes = plt.subplots(4, len(show), figsize=(14, 9.5))
    for r, fname in enumerate(FAMS):
        fam = configs.FAMILIES[fname]
        z = load_seq(d, fam, 0)
        if z is None:
            continue
        B = z["beliefs"]
        C = belief_colors(B)
        g = pr[(pr.family == fname) & (pr.seed == 0) & (pr.param == fam.label(fam.representative))].set_index("layer")
        for c, L in enumerate(show):
            ax = axes[r, c]
            simplex_frame(ax, B.shape[1])
            Y = np.clip(z["decoded_by_layer"][L].astype(float), -0.5, 1.5)
            ax.scatter(*simplex_xy(Y).T, s=0.8, c=C, linewidths=0, alpha=0.5)
            ax.set_xlim(-0.35, 1.35)
            ax.set_ylim(-0.3, 1.25)
            ax.set_title(f"layer {L}, R² {g.loc[L, 'r2_blocked']:.2f}", fontsize=8)
        axes[r, 0].text(-0.2, 0.5, fname, transform=axes[r, 0].transAxes, rotation=90, va="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(figs / "fig5_layers.png", dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------- figure 8
def fig_all_hmms(figs: Path, pr: pd.DataFrame, nl: pd.DataFrame, kl: pd.DataFrame, lines: list):
    """One value per HMM (family and parametrization), the statistic of Table 3 of the paper: the
    R² of each layer is averaged over the sequences, and the peak is the maximum over layers."""
    splits = ["r2_random", "r2_contiguous", "r2_heldout_seq", "r2_blocked"]
    per = pr.groupby(["family", "param", "layer"])[splits].mean().groupby(["family", "param"]).max()
    cs = nl[nl.null == "circular_shift"].groupby(["family", "param"]).r2_blocked.max().rename("null_max")
    k = kl.copy()
    k["kstar"] = k.apply(matched_order, axis=1)
    kk = k.groupby(["family", "param"]).agg(kl_model=("kl_model", "mean"), kl_1hmm=("kl_1hmm", "mean"),
                                            kstar=("kstar", "median"))
    per = per.join(cs).join(kk).reset_index()

    # The y axis of the R² panels is broken at 0.55: the model values sit near 1 and the null values
    # lie below zero, and one linear axis would compress the model values into a line.
    fig = plt.figure(figsize=(14, 9.5))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.9, 1], hspace=0.38)
    r2_gs = outer[0].subgridspec(2, 4, height_ratios=[1.2, 0.7], hspace=0.06)
    kl_gs = outer[1].subgridspec(1, 4)
    axes = np.array([[fig.add_subplot(r2_gs[i, c]) for c in range(4)] for i in range(2)]
                    + [[fig.add_subplot(kl_gs[0, c]) for c in range(4)]])
    lines += ["## All parametrizations", "",
              "One value per HMM: the R² of each layer averaged over its 10 sequences, then the maximum over "
              "layers. Median over the 10 parametrizations of each family, with the range in brackets. Paper: "
              "Table 3, Qwen3.5-4B, medians over the same 10 parametrizations. Circular-shift null: the largest "
              "of the 200 null values of each HMM.", "",
              "| Family | HMMs | Random | Paper | Contiguous | Paper | Held-out sequence | Paper | Blocked | "
              "Circular-shift null, largest | KL model (nats) | KL 1-HMM (nats) | k* |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rng_fmt = lambda x, d=3: f"{np.median(x):.{d}f} [{np.min(x):.{d}f}, {np.max(x):.{d}f}]"  # noqa: E731
    for c, fname in enumerate(FAMS):
        g = per[per.family == fname]
        if g.empty:
            continue
        paper = configs.PAPER_R2_QWEN35_4B[fname]
        groups = [g.r2_random, g.r2_contiguous, g.r2_heldout_seq, g.r2_blocked, g.null_max]
        labs = ["random", "contiguous", "held-out seq.", "blocked", "circular shift" + chr(10) + "(largest)"]
        top, bot = axes[0, c], axes[1, c]
        strip(top, groups, labs, [ALT, ALT, ALT, MODEL, NULL], s=14, alpha=0.8)
        strip(bot, groups, labs, [ALT, ALT, ALT, MODEL, NULL], s=14, alpha=0.8, floor=-3)
        for ax in (top, bot):
            ax.axvspan(3.5, 4.5, color="#f3f3f3", zorder=0)
        for i, v in enumerate(paper):
            top.plot([i - 0.3, i + 0.3], [v, v], color="#ec4647", lw=1.5, zorder=5)
        top.set_ylim(0.55, 1.01)
        bot.set_ylim(-3.05, 0.55)
        top.spines["bottom"].set_visible(False)
        top.tick_params(axis="x", bottom=False, labelbottom=False)
        top.set_title(f"{fname} ({len(g)} HMMs)")
        if c == 0:
            top.set_ylabel("peak R² per HMM" + chr(10) + "(red: paper median)")
            bot.set_ylabel("peak R² per HMM," + chr(10) + "continued")
        ax = axes[2, c]
        for _, r in g.iterrows():
            ax.plot([0, 1], [r.kl_model, r.kl_1hmm], color="#bbbbbb", lw=0.8, zorder=1)
        ax.scatter(np.zeros(len(g)), g.kl_model, color=MODEL, s=16, zorder=3, label="model")
        ax.scatter(np.ones(len(g)), g.kl_1hmm, color=NULL, s=16, zorder=3, label="1-HMM baseline")
        ax.set_yscale("log")
        ax.set_xlim(-0.5, 1.5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["model", "1-HMM"])
        ax.set_title(f"k* median {np.median(g.kstar):.1f} (range {g.kstar.min():.1f} to {g.kstar.max():.1f})",
                     fontsize=8, color="#666666")
        if c == 0:
            ax.set_ylabel("mean KL per HMM (nats)")
        lines.append(f"| {fname} | {len(g)} | {rng_fmt(g.r2_random)} | {paper[0]:.3f} | {rng_fmt(g.r2_contiguous)} | "
                     f"{paper[1]:.3f} | {rng_fmt(g.r2_heldout_seq)} | {paper[2]:.3f} | {rng_fmt(g.r2_blocked)} | "
                     f"{rng_fmt(g.null_max, 2)} | {rng_fmt(g.kl_model, 4)} | {rng_fmt(g.kl_1hmm, 4)} | "
                     f"{rng_fmt(g.kstar, 1)} |")
    lines.append("")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.95, bottom=0.05)
    fig.savefig(figs / "fig8_all_hmms.png", dpi=170)
    plt.close(fig)
    per.to_csv(figs.parent / "per_hmm.csv", index=False)


# ---------------------------------------------------------------- figures 6 and 7
def fig_edits(figs: Path, iv: pd.DataFrame, lines: list):
    k = int(iv.k.max())
    ed = iv[(iv.layer >= 0) & (iv.k == k)]
    ref = iv[(iv.rule == "none") & (iv.k == k)]
    n_layers = int(iv.layer.max()) + 1
    late = ed[ed.layer >= 2 * n_layers // 3]
    key = ["family", "seed", "position"]
    rules = [("patch", MODEL), ("steer", ALT), ("probe_dir", "#00b894"), ("random_dir", "#6a4ce2")]

    fig, axes = plt.subplots(4, 2, figsize=(13, 12), gridspec_kw=dict(width_ratios=[1.3, 1.7]))
    lines += [f"## Edits (k = {k}, final third of layers)", "",
              "KL in nats from the target belief's next-token probabilities to the prediction after the edit, "
              "averaged over the final third of the edited layers for each measurement position, then mean over "
              "positions with a 95 percent bootstrap interval. The unedited row is the KL from the same target "
              "to the prediction without an edit.", "",
              "| Family | Positions | Unedited | Patch | Steer | Probe direction | Random direction | Patch, random target | Steer, random target | Unedited, random target |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r, fname in enumerate(FAMS):
        e = ed[ed.family == fname]
        if e.empty:
            continue
        ax = axes[r, 0]
        cond = e[e.condition == "past_inconsistent"]
        for rule, c in rules:
            m = cond[cond.rule == rule].groupby("layer").kl_target
            cis = np.array([boot_ci(v, n=500) for _, v in m])
            ax.semilogy(m.mean().index, cis[:, 0], color=c, lw=1.6, label=rule.replace("_", " "))
            ax.fill_between(m.mean().index, cis[:, 1], cis[:, 2], color=c, alpha=0.2, lw=0)
        u = ref[(ref.family == fname) & (ref.condition == "past_inconsistent")].kl_target
        ax.axhspan(*np.percentile(u, [25, 75]), color=NULL, alpha=0.25, lw=0, label="unedited (25-75%)")
        ax.axhline(u.median(), color=NULL, lw=1)
        ax.set_xlabel("edited layer")
        ax.set_ylabel(f"{fname}\nKL to the target (nats)")
        if r == 0:
            ax.legend(fontsize=6.5, ncol=2)

        ax = axes[r, 1]
        lt = late[late.family == fname].groupby(key + ["rule", "condition"]).kl_target.mean().reset_index()
        rf = ref[ref.family == fname]
        get = lambda rule, cnd: lt[(lt.rule == rule) & (lt.condition == cnd)].kl_target.values  # noqa: E731
        groups = [rf[rf.condition == "past_inconsistent"].kl_target, get("patch", "past_inconsistent"),
                  get("steer", "past_inconsistent"), get("probe_dir", "past_inconsistent"),
                  get("random_dir", "past_inconsistent"), rf[rf.condition == "random"].kl_target,
                  get("patch", "random"), get("steer", "random")]
        labs = ["unedited", "patch", "steer", "probe dir.", "random dir.", "unedited", "patch", "steer"]
        cols = [NULL, MODEL, ALT, "#00b894", "#6a4ce2", NULL, MODEL, ALT]
        strip(ax, [np.clip(g, 1e-5, None) for g in groups], labs, cols, log=True, s=12, alpha=0.8)
        ax.axvspan(4.5, 7.5, color="#f3f3f3", zorder=0)
        ax.text(2, 1.02, "target: donor belief", transform=ax.get_xaxis_transform(), ha="center", fontsize=7)
        ax.text(6, 1.02, "control: random belief edited in", transform=ax.get_xaxis_transform(), ha="center",
                fontsize=7, color="#666666")
        ax.set_ylabel("log10 KL to the target (nats)")
        n_pos = len(groups[0])
        lines.append(f"| {fname} | {n_pos} | " + " | ".join(fmt_ci(g, 3) for g in
                     [groups[0], groups[1], groups[2], groups[3], groups[4], groups[6], groups[7], groups[5]]) + " |")
    lines.append("")
    fig.tight_layout()
    fig.savefig(figs / "fig6_edits.png", dpi=170)
    plt.close(fig)

    # Figure 7: change of the probe readout against change of the prediction after an edit.
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    lines += ["## Edit directions", "",
              "L1 distance between the belief read out by the last-layer probe and the target belief, after an "
              "edit in the final third of layers, and the KL of the prediction to the target. Mean over "
              "positions with a 95 percent bootstrap interval, past-inconsistent targets.", "",
              "| Family | Rule | Readout to target (L1) | KL to target (nats) |", "|---|---|---|---|"]
    for ax, fname in zip(axes, FAMS):
        lt = late[(late.family == fname) & (late.condition == "past_inconsistent")]
        if lt.empty:
            continue
        lt = lt.groupby(key + ["rule"])[["read_last_to_target", "kl_target"]].mean().reset_index()
        rf = ref[(ref.family == fname) & (ref.condition == "past_inconsistent")]
        ax.scatter(rf.read_last_to_target, rf.kl_target, s=12, color="#555555", label="unedited", zorder=3)
        for rule, c in rules:
            q = lt[lt.rule == rule]
            ax.scatter(q.read_last_to_target, q.kl_target, s=12, color=c, label=rule.replace("_", " "), alpha=0.8)
            lines.append(f"| {fname} | {rule} | {fmt_ci(q.read_last_to_target, 3)} | {fmt_ci(q.kl_target, 3)} |")
        lines.append(f"| {fname} | none | {fmt_ci(rf.read_last_to_target, 3)} | {fmt_ci(rf.kl_target, 3)} |")
        # Two beliefs on the simplex are at most 2 apart in L1, so a readout beyond 2 lies off the simplex.
        ax.axvline(2, color="#999999", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(fname)
        ax.set_xlabel("last-layer readout, L1 distance to target" + chr(10) + "(dotted: largest distance on the simplex)")
    axes[0].set_ylabel("KL of the prediction to the target (nats)")
    axes[0].legend(fontsize=6.5)
    lines.append("")
    fig.tight_layout()
    fig.savefig(figs / "fig7_directions.png", dpi=170)
    plt.close(fig)


def read_all(d: Path, kind: str) -> pd.DataFrame:
    fs = sorted((d / "collect").glob(f"*_{kind}.csv"))
    return pd.concat([pd.read_csv(f, dtype={"param": str}) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--out", default="results")
    ap.add_argument("--only", nargs="*", default=None, help="subset of: processes prediction probes all geometry edits")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    d = Path(args.out) / args.model.split("/")[-1]
    figs = d / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    want = set(args.only or ["processes", "prediction", "probes", "all", "geometry", "edits"])
    lines = [f"# Report tables for {args.model}", ""]
    if "processes" in want:
        fig_processes(figs)
    kl, pr, nl = read_all(d, "kl"), read_all(d, "probes"), read_all(d, "nulls")
    if "prediction" in want and not kl.empty:
        fig_prediction(d, figs, kl, lines)
    if "probes" in want and not pr.empty:
        fig_probes(figs, pr, nl, kl, lines)
    if "all" in want and not pr.empty:
        fig_all_hmms(figs, pr, nl, kl, lines)
    if "geometry" in want and not pr.empty:
        fig_geometry(d, figs, pr)
    ivf = d / "interventions_representative.csv"
    if "edits" in want and ivf.exists():
        fig_edits(figs, pd.read_csv(ivf), lines)
    # A partial run prints its tables and leaves the full table file unchanged.
    if args.only is None:
        (d / "tables_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
