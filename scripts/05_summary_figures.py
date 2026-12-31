"""Two summary figures for SUMMARY.tex, at print size (7.1 inches wide), from the outputs of
01_collect.py and 02_intervene.py.

    summary_readout     true and decoded beliefs of one sequence per family, and the peak R² of
                        every HMM against its circular-shift null and the paper median
    summary_use         KL of the k-HMM baselines against k with the matched order of every HMM,
                        and the edits pooled over the four families

Outputs: results/<model>/figures/summary_readout.{pdf,png}, summary_use.{pdf,png}.
"""
from __future__ import annotations

import argparse
import sys
from importlib import import_module
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bic import configs  # noqa: E402

F = import_module("04_figures")
FAMS, INK, NULL = F.FAMS, F.INK, "#9c9c9c"
RULES = [("patch", "#257de0", "patch"), ("steer", "#f47230", "steer"),
         ("probe_dir", "#00b894", "probe direction"), ("random_dir", "#6a4ce2", "random direction")]
PAPER_RED = "#d03b3b"

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def letter(ax, s, x=-0.18, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def save(fig, figs: Path, name: str):
    fig.savefig(figs / f"{name}.pdf")
    fig.savefig(figs / f"{name}.png", dpi=300)
    plt.close(fig)


def fig_readout(d: Path, figs: Path):
    per = pd.read_csv(d / "per_hmm.csv", dtype={"param": str})
    fig = plt.figure(figsize=(7.1, 3.3))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.25, 1], wspace=0.28)
    left = gs[:, 0].subgridspec(2, 4, hspace=0.22, wspace=0.22)
    rng = np.random.default_rng(0)
    for c, fname in enumerate(FAMS):
        fam = configs.FAMILIES[fname]
        z = F.load_seq(d, fam, 0)
        B = z["beliefs"].astype(float)
        D = z["decoded_by_layer"][int(z["peak_layer"])].astype(float)
        idx = rng.choice(len(B), 2500, replace=False)
        n_s = B.shape[1]
        for r, (X, lab) in enumerate(((B, "true belief"), (D, f"decoded, layer {int(z['peak_layer'])}"))):
            ax = fig.add_subplot(left[r, c])
            F.simplex_frame(ax, n_s, fontsize=6)
            ax.scatter(*F.simplex_xy(X[idx]).T, s=0.6, c=F.belief_colors(B[idx]), linewidths=0, alpha=0.7,
                       rasterized=True)
            ax.set_title(fname if r == 0 else "", pad=9)
            ax.text(0.5, -0.04, lab, transform=ax.transAxes, ha="center", va="top", fontsize=6, color="#555555")
            if c == 0:
                letter(ax, "a" if r == 0 else "b", x=-0.12, y=1.0)

    # Peak R² per HMM with a broken y axis: the model values lie near 1 and the null values below 0.
    right = gs[:, 1].subgridspec(2, 1, height_ratios=[1.5, 1], hspace=0.06)
    top, bot = fig.add_subplot(right[0]), fig.add_subplot(right[1])
    for i, fname in enumerate(FAMS):
        g = per[per.family == fname]
        for ax in (top, bot):
            jit = rng.uniform(-0.09, 0.09, len(g))
            ax.scatter(i - 0.2 + jit, g.r2_random, s=6, color="#f47230", linewidths=0, zorder=3,
                       label="random split" if i == 0 else None)
            ax.scatter(i + 0.05 + jit, g.r2_blocked, s=6, color="#257de0", linewidths=0, zorder=3,
                       label="blocked split" if i == 0 else None)
            ax.scatter(i + 0.3 + jit, np.clip(g.null_max, -2.95, None), s=6, facecolors="none",
                       edgecolors=NULL, linewidths=0.6, zorder=3, label="null, largest" if i == 0 else None)
        top.plot([i - 0.32, i - 0.08], [configs.PAPER_R2_QWEN35_4B[fname][0]] * 2, color=PAPER_RED, lw=1.2,
                 label="paper median" if i == 0 else None)
    top.set_ylim(0.55, 1.01)
    bot.set_ylim(-3.0, 0.4)
    top.spines["bottom"].set_visible(False)
    top.tick_params(axis="x", bottom=False, labelbottom=False)
    bot.set_xticks(range(4))
    bot.set_xticklabels(FAMS)
    top.set_ylabel("peak R² per HMM")
    bot.set_ylabel("continued")
    bot.text(-0.45, 0.3, "null values below −3\nshown at −3", fontsize=5.5, color="#666666", ha="left", va="top")
    h, lb = top.get_legend_handles_labels()
    top.legend(h, lb, loc="lower right", handletextpad=0.2, borderaxespad=0.1)
    letter(top, "c", x=-0.32, y=1.0)
    for ax in (top, bot):
        ax.set_xlim(-0.5, 3.5)
    save(fig, figs, "summary_readout")


def fig_use(d: Path, figs: Path):
    kl = F.read_all(d, "kl")
    iv = pd.read_csv(d / "interventions_representative.csv")
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.05), gridspec_kw=dict(width_ratios=[1, 1.15, 1.35, 1.1],
                                                                           wspace=0.45))
    # a: KL of the k-HMM baselines against k, one line per HMM, and the matched order of the model.
    ax = axes[0]
    ks = np.arange(13)
    for (_, _), g in kl.groupby(["family", "param"]):
        curve = np.array([g[f"kl_{k}hmm"].mean() for k in ks])
        ax.plot(ks, curve, color="#c8c8c8", lw=0.5, zorder=1)
        kstar = np.median(g.apply(F.matched_order, axis=1))
        ax.scatter([min(kstar, 12)], [g.kl_model.mean()], s=5, color="#257de0", linewidths=0, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1)
    ax.set_xlabel("letters of memory, k")
    ax.set_ylabel("KL to the true prediction (nats)")
    letter(ax, "a", x=-0.38)

    k = int(iv.k.max())
    ed = iv[(iv.layer >= 0) & (iv.k == k)]
    ref = iv[(iv.rule == "none") & (iv.k == k)]
    n_layers = int(iv.layer.max()) + 1
    cond = ed[ed.condition == "past_inconsistent"]

    # b: KL to the donor target against the edited layer, 120 positions pooled over the families.
    ax = axes[1]
    u = ref[ref.condition == "past_inconsistent"].kl_target
    ax.axhspan(*np.percentile(u, [25, 75]), color=NULL, alpha=0.25, lw=0)
    ax.axhline(np.median(u), color=NULL, lw=0.8)
    for rule, c, lab in RULES:
        m = cond[cond.rule == rule].groupby("layer").kl_target
        ci = np.array([F.boot_ci(v, n=500) for _, v in m])
        ax.plot(m.mean().index, ci[:, 0], color=c, lw=1.1, label=lab)
        ax.fill_between(m.mean().index, ci[:, 1], ci[:, 2], color=c, alpha=0.2, lw=0)
    ax.set_yscale("log")
    ax.set_xlabel("edited layer")
    ax.set_ylabel("KL to the target (nats)")
    letter(ax, "b", x=-0.36)

    # c: one point per measurement position, edits averaged over the final third of the layers.
    ax = axes[2]
    late = ed[ed.layer >= 2 * n_layers // 3]
    key = ["family", "seed", "position", "rule", "condition"]
    lt = late.groupby(key).kl_target.mean().reset_index()
    get = lambda rule, cnd: lt[(lt.rule == rule) & (lt.condition == cnd)].kl_target.values  # noqa: E731
    groups = [u.values] + [get(r, "past_inconsistent") for r, _, _ in RULES] + [get("patch", "random")]
    labs = ["unedited", "patch", "steer", "probe", "random", "patch, random target"]
    cols = [NULL] + [c for _, c, _ in RULES] + ["#257de0"]
    F.strip(ax, groups, labs, cols, log=True, s=3, alpha=0.7)
    ax.axvspan(4.5, 5.5, color="#f1f1f1", zorder=0)
    ax.set_ylabel("log10 KL to the target (nats)")
    ax.tick_params(axis="x", labelsize=6)
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
    letter(ax, "c", x=-0.3)

    # d: change of the decoded belief against change of the prediction after an edit.
    ax = axes[3]
    lc = late[late.condition == "past_inconsistent"].groupby(["family", "seed", "position", "rule"])[
        ["read_last_to_target", "kl_target"]].mean().reset_index()
    rf = ref[ref.condition == "past_inconsistent"]
    ax.scatter(rf.read_last_to_target, rf.kl_target, s=3, color="#555555", linewidths=0, label="unedited")
    for rule, c, lab in RULES:
        q = lc[lc.rule == rule]
        ax.scatter(q.read_last_to_target, q.kl_target, s=3, color=c, linewidths=0, alpha=0.8)
    ax.axvline(2, color="#999999", lw=0.6, ls=":")
    ax.text(2.3, 3e-4, "L1 = 2", fontsize=5.5, color="#666666", va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("readout, L1 distance to target")
    ax.set_ylabel("KL to the target (nats)")
    letter(ax, "d", x=-0.38)
    handles = [Patch(color=NULL, alpha=0.5, label="unedited")] + [
        Line2D([], [], color=c, lw=1.5, label=lab) for _, c, lab in RULES]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.62, 1.1), handlelength=1.4,
               columnspacing=1.0)
    save(fig, figs, "summary_use")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)
    d = Path(args.out) / args.model.split("/")[-1]
    figs = d / "figures"
    fig_readout(d, figs)
    fig_use(d, figs)


if __name__ == "__main__":
    main()
