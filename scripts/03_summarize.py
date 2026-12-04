"""Tables and figures from the outputs of 01_collect.py and 02_intervene.py.

Tables (results/<model>/tables.md):
    prediction   mean KL of the model and of the 1-, 2-, and 4-HMM baselines per family, and the
                 matched order k*, the order at which the k-HMM baseline reaches the model's KL
                 (linear interpolation over k)
    probes       peak R² per family under the three splits next to Table 3 of the paper, with the
                 control R² at the same layer, as medians over parametrizations of the seed means
    edits        mean KL to the target and to the true belief per rule and condition at k = 10,
                 averaged over the final third of layers

Figures (results/<model>/figures/): R² by layer, KL against k, and edit KL by layer.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bic import configs  # noqa: E402


def matched_order(row: pd.Series) -> float:
    ks = np.arange(13)
    ref = np.array([row[f"kl_{k}hmm"] for k in ks])
    below = np.flatnonzero(ref <= row["kl_model"])
    if len(below) == 0:
        return float("inf")
    j = below[0]
    if j == 0:
        return 0.0
    return float(j - 1 + (ref[j - 1] - row["kl_model"]) / (ref[j - 1] - ref[j]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)
    d = Path(args.out) / args.model.split("/")[-1]
    figs = d / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    lines = [f"# Results for {args.model}", ""]

    if (d / "kl.csv").exists():
        kl = pd.read_csv(d / "kl.csv")
        kl["k_star"] = kl.apply(matched_order, axis=1)
        t = kl.groupby("family").agg(n=("seed", "size"), kl_model=("kl_model", "mean"),
                                     kl_1hmm=("kl_1hmm", "mean"), kl_2hmm=("kl_2hmm", "mean"),
                                     kl_4hmm=("kl_4hmm", "mean"), k_star=("k_star", "median"))
        lines += ["## Prediction (KL in nats, window mean, mean over sequences)", "", t.round(4).to_markdown(), ""]
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for fam, g in kl.groupby("family"):
            ref = g[[f"kl_{k}hmm" for k in range(13)]].mean()
            line, = ax.semilogy(range(13), ref.values, label=fam)
            ax.axhline(g["kl_model"].mean(), color=line.get_color(), ls=":")
        ax.set(xlabel="k (tokens seen by the k-HMM baseline)", ylabel="KL (nats)")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(figs / "kl_vs_k.png", dpi=150)

    if (d / "probes.csv").exists():
        pr = pd.read_csv(d / "probes.csv")
        by =pr.groupby(["family", "param", "layer"]).mean(numeric_only=True).reset_index()
        rows = []
        for (fam, param), g in by.groupby(["family", "param"]):
            best = g.loc[g["r2_random"].idxmax()]
            rows.append(dict(family=fam, param=param, layer=int(best["layer"]),
                             random=best["r2_random"], contiguous=g["r2_contiguous"].max(),
                             heldout_seq=g["r2_heldout_seq"].max(),
                             shuffled_ctl=best["r2_shuffled"], dirichlet_ctl=best["r2_dirichlet"]))
        peak = pd.DataFrame(rows).groupby("family").median(numeric_only=True)
        paper = pd.DataFrame(configs.PAPER_R2_QWEN35_4B, index=["paper_random", "paper_contiguous",
                                                                 "paper_heldout_seq"]).T
        lines += ["## Peak probe R² (median over parametrizations)", "",
                  peak.join(paper).round(3).to_markdown(), "",
                  "Paper values: Balcells et al. (2026), Table 3, Qwen3.5-4B.", ""]
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for fam, g in by.groupby("family"):
            m = g.groupby("layer")["r2_random"].median()
            ax.plot(m.index, m.values, label=fam)
        ax.set(xlabel="layer", ylabel="held-out R² (random split)", ylim=(-0.05, 1.02))
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(figs / "r2_by_layer.png", dpi=150)

    if (d / "interventions.csv").exists():
        iv = pd.read_csv(d / "interventions.csv")
        ed = iv[iv["layer"] >= 0]
        n_layers = ed["layer"].max() + 1
        late = ed[(ed["layer"] >= 2 * n_layers // 3) & (ed["k"] == ed["k"].max())]
        t = late.groupby(["rule", "condition"])[["kl_target", "kl_true"]].agg(["mean", "sem"])
        unedited = iv[iv["condition"] == "unedited"]["kl_true"].mean()
        lines += [f"## Edits at k = {int(ed['k'].max())}, final third of layers", "",
                  t.round(4).to_markdown(), "", f"Unedited model, KL to the true NTP: {unedited:.4f}", ""]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
        for ax, rule in zip(axes, ["patch", "steer"]):
            g = ed[(ed["rule"] == rule) & (ed["k"] == ed["k"].max())]
            for cond, gc in g.groupby("condition"):
                m = gc.groupby("layer")[["kl_target", "kl_true"]].mean()
                line, = ax.semilogy(m.index, m["kl_target"], label=f"{cond}, to target")
                ax.semilogy(m.index, m["kl_true"], ls=":", color=line.get_color())
            ax.axhline(unedited, color="k", ls=":")
            ax.set(title=rule, xlabel="layer")
        axes[0].set_ylabel("KL (nats)")
        axes[0].legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(figs / "edits_by_layer.png", dpi=150)

    (d / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
