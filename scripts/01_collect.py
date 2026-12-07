"""In-context prediction and belief probes (Balcells et al. 2026, Sections 4 and 5, Table 3).

One chunked pass per sequence gives the residual stream at every layer on the analysis window and
the model's prediction there. For every (family, parametrization, seed) the script records

    the mean KL from the true NTP to the model's prediction, and the same KL for the k-HMM
        baselines (k = 0 .. 12), which predict from the last k tokens only
    the R² of the k-HMM belief against the true belief (no fit), which is the part of the belief
        that the last k tokens determine
    per layer: the held-out R² of the belief probe under the random split of the paper (20 percent
        train), the contiguous split (first 20 percent of the window train), the blocked split
        (5 folds with a gap of 100 positions, see bic/probes.py), and the held-out-sequence split
        (probe trained on the sequence with the previous seed), and the R² of the shuffled and
        Dirichlet controls under the random split
    at the peak layer of the blocked split: the blocked R² of the two controls and of 20
        circular shifts of the beliefs against the activations (the null distribution)

and one file per sequence with the per-position data used by the figures: the tokens and beliefs
of the window, the per-position KL of the model and of the k-HMM baselines, the letter
probabilities of the model, the out-of-fold decoded beliefs at every layer, and the projection of
the activations on their top principal components at every layer.

Outputs, in results/<model>/collect/: <hmm>_kl.csv, <hmm>_probes.csv, <hmm>_nulls.csv, and
seq/<hmm>_s<seed>.npz, where <hmm> names the family and the parametrization.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bic import configs, hmm  # noqa: E402
from bic.model import LM, full_vocab_kl  # noqa: E402
from bic.probes import (blocked_folds, blocked_r2, circular_shifts, controls, fit, predict,  # noqa: E402
                        probe_r2, r2, split)

K_BASELINES = range(0, 13)
N_SHIFTS = 20
MIN_SHIFT = 500
N_PC_ALL = 3     # principal components stored at every layer
N_PC_PEAK = 10   # principal components stored at the peak layer


def hmm_list(scope: str, families: list[str]):
    """(family, parametrization) pairs, representative parametrizations first."""
    fams = [configs.FAMILIES[f] for f in families]
    rep = [(f, f.representative) for f in fams]
    rest = [(f, p) for f in fams for p in f.params if p != f.representative]
    return {"representative": rep, "rest": rest, "all": rep + rest}[scope]


def tag(fam, p) -> str:
    return f"{fam.name}_{fam.label(p).replace(', ', '-')}"


@torch.no_grad()
def pca(X: torch.Tensor, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Scores on the top n principal components and the explained-variance ratio of the top 10."""
    Xc = X - X.mean(dim=0)
    U, S, _ = torch.linalg.svd(Xc, full_matrices=False)
    var = S ** 2
    return (U[:, :n] * S[:n]).cpu().numpy(), (var[:10] / var.sum()).cpu().numpy()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--families", nargs="+", default=list(configs.FAMILIES))
    ap.add_argument("--scope", choices=["representative", "rest", "all"], default="representative",
                    help="the representative parametrization of each family, the other nine, or all ten")
    ap.add_argument("--n_seeds", type=int, default=configs.N_SEEDS)
    ap.add_argument("--seq_len", type=int, default=configs.SEQ_LEN)
    ap.add_argument("--window_start", type=int, default=configs.WINDOW_START)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    out = Path(args.out) / args.model.split("/")[-1] / "collect"
    (out / "seq").mkdir(parents=True, exist_ok=True)
    lm = LM(args.model, dtype=args.dtype)
    layers = list(range(lm.n_layers))
    win = np.arange(args.window_start, args.seq_len)
    folds = blocked_folds(len(win))

    for fam, p in hmm_list(args.scope, args.families):
        T = fam.matrices(p)
        M = hmm.emission_matrix(T)
        name = tag(fam, p)
        kl_rows, probe_rows, null_rows = [], [], []
        prev = None  # probe weights per layer from the previous seed (held-out-sequence split)
        for seed in range(args.n_seeds):
            t0 = time.time()
            tokens = hmm.sample(T, args.seq_len, seed)
            B = hmm.beliefs(T, tokens)
            ids, pos, letter_ids = lm.encode(tokens, fam.letters)
            acts, final, _ = lm.run(ids, layers, pos[win], chunk=args.chunk)
            base = dict(family=fam.name, param=fam.label(p), seed=seed)

            # Section 4: KL of the model and of the k-HMM baselines on the window, per position.
            p_true = B[win] @ M
            logq = lm.letter_logprobs(final, letter_ids)
            kl_pos = full_vocab_kl(p_true, logq)
            kh = {k: hmm.suffix_beliefs(T, tokens, win, k) for k in K_BASELINES}
            kl_k = np.stack([hmm.kl(p_true, kh[k] @ M) for k in K_BASELINES])
            row = dict(base, kl_model=float(kl_pos.mean()))
            for k in K_BASELINES:
                row[f"kl_{k}hmm"] = float(kl_k[k].mean())
                row[f"r2_{k}hmm"] = r2(torch.as_tensor(B[win]), torch.as_tensor(kh[k]))
            kl_rows.append(row)

            # Section 5: probes per layer under four splits, and the two controls.
            Y = torch.as_tensor(B[win], device=lm.device)
            ctl = {k: torch.as_tensor(v, device=lm.device) for k, v in controls(B[win], seed).items()}
            tr, te = split(len(win), configs.TRAIN_FRAC, seed)
            n_tr = len(tr)
            ctr, cte = np.arange(n_tr), np.arange(n_tr, len(win))
            weights, oof = {}, {}
            for l in layers:
                X = acts[l]
                W = fit(X[tr], Y[tr])
                weights[l] = W
                rb, oof[l] = blocked_r2(X, Y, folds)
                rec = dict(base, layer=l,
                           r2_random=r2(Y[te], predict(X[te], W)),
                           r2_contiguous=probe_r2(X, Y, ctr, cte),
                           r2_blocked=rb,
                           r2_heldout_seq=(r2(Y, predict(X, prev[l])) if prev else np.nan))
                for cname, Yc in ctl.items():
                    rec[f"r2_{cname}"] = probe_r2(X, Yc, tr, te)
                probe_rows.append(rec)
            prev = weights

            # Null distributions at the peak layer of the blocked split.
            recs = probe_rows[-lm.n_layers:]
            best = max(layers, key=lambda l: recs[l]["r2_blocked"])
            X = acts[best]
            for cname, Yc in ctl.items():
                null_rows.append(dict(base, layer=best, null=cname, shift=0,
                                      r2_blocked=blocked_r2(X, Yc, folds)[0]))
            for s in circular_shifts(len(win), N_SHIFTS, MIN_SHIFT, seed):
                Ys = torch.roll(Y, shifts=int(s), dims=0)
                null_rows.append(dict(base, layer=best, null="circular_shift", shift=int(s),
                                      r2_blocked=blocked_r2(X, Ys, folds)[0]))

            # Per-position data for the figures.
            pcs, evr = zip(*(pca(acts[l], N_PC_ALL) for l in layers))
            peak_pcs, _ = pca(acts[best], N_PC_PEAK)
            np.savez_compressed(
                out / "seq" / f"{name}_s{seed}.npz",
                tokens=tokens.astype(np.int8), window_start=args.window_start,
                beliefs=B[win].astype(np.float32), kl_model=kl_pos.astype(np.float32),
                kl_khmm=kl_k.astype(np.float32), p_model=np.exp(logq).astype(np.float32),
                p_true=p_true.astype(np.float32), peak_layer=best,
                decoded_by_layer=np.stack([oof[l].float().cpu().numpy() for l in layers]).astype(np.float16),
                pcs=np.stack(pcs).astype(np.float16), evr=np.stack(evr), peak_pcs=peak_pcs.astype(np.float32))
            del acts, final, oof
            torch.cuda.empty_cache()
            print(f"{fam.name} ({fam.label(p)}) seed {seed}: KL {row['kl_model']:.4f}, blocked peak layer {best}, "
                  f"R² {recs[best]['r2_blocked']:.3f}, {time.time() - t0:.0f} s", flush=True)

        pd.DataFrame(kl_rows).to_csv(out / f"{name}_kl.csv", index=False)
        pd.DataFrame(probe_rows).to_csv(out / f"{name}_probes.csv", index=False)
        pd.DataFrame(null_rows).to_csv(out / f"{name}_nulls.csv", index=False)


if __name__ == "__main__":
    main()
