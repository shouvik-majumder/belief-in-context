"""In-context prediction and belief probes (Balcells et al. 2026, Sections 4 and 5, Table 3).

One chunked pass per sequence gives the residual stream at every layer on the analysis window and
the model's prediction there. For every (family, parametrization, seed) the script records

    the mean KL from the true NTP to the model's prediction, and the same KL for the k-HMM
        baselines (k = 0 .. 12), which predict from the last k tokens only
    per layer: the held-out R² of the belief probe under the random split (20 percent train),
        the contiguous split (first 20 percent of the window train), and the held-out-sequence
        split (probe trained on the previous seed's sequence), and the R² of the two controls
    the decoded beliefs on the test rows at the best layer, for the geometry figures

Outputs: results/<model>/kl.csv, probes.csv, geometry.npz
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
from bic.probes import controls, fit, predict, probe_r2, r2, split  # noqa: E402

K_BASELINES = range(0, 13)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--families", nargs="+", default=list(configs.FAMILIES))
    ap.add_argument("--scope", choices=["representative", "all"], default="representative",
                    help="the representative parametrization of each family, or all ten")
    ap.add_argument("--n_seeds", type=int, default=configs.N_SEEDS)
    ap.add_argument("--seq_len", type=int, default=configs.SEQ_LEN)
    ap.add_argument("--window_start", type=int, default=configs.WINDOW_START)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    out = Path(args.out) / args.model.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    lm = LM(args.model, dtype=args.dtype)
    layers = list(range(lm.n_layers))
    kl_rows, probe_rows, geometry = [], [], {}

    for fam in (configs.FAMILIES[f] for f in args.families):
        plist = [fam.representative] if args.scope == "representative" else fam.params
        for p in plist:
            T, M = fam.matrices(p), None
            M = hmm.emission_matrix(T)
            prev = None  # probe weights per layer from the previous seed (held-out-sequence split)
            for seed in range(args.n_seeds):
                t0 = time.time()
                tokens = hmm.sample(T, args.seq_len, seed)
                B = hmm.beliefs(T, tokens)
                win = np.arange(args.window_start, args.seq_len)
                ids, pos, letter_ids = lm.encode(tokens, fam.letters)
                acts, final, _ = lm.run(ids, layers, pos[win], chunk=args.chunk)

                # Section 4: KL of the model and of the k-HMM baselines on the window.
                p_true = B[win] @ M
                row = dict(family=fam.name, param=fam.label(p), seed=seed,
                           kl_model=float(full_vocab_kl(p_true, lm.letter_logprobs(final, letter_ids)).mean()))
                for k in K_BASELINES:
                    row[f"kl_{k}hmm"] = float(hmm.kl(p_true, hmm.suffix_beliefs(T, tokens, win, k) @ M).mean())
                kl_rows.append(row)

                # Section 5: probes per layer under three splits, and the two controls.
                Y = torch.as_tensor(B[win], device=lm.device)
                ctl = {k: torch.as_tensor(v, device=lm.device) for k, v in controls(B[win], seed).items()}
                tr, te = split(len(win), configs.TRAIN_FRAC, seed)
                n_tr = len(tr)
                ctr, cte = np.arange(n_tr), np.arange(n_tr, len(win))
                weights = {}
                for l in layers:
                    X = acts[l]
                    W = fit(X[tr], Y[tr])
                    weights[l] = W
                    rec = dict(family=fam.name, param=fam.label(p), seed=seed, layer=l,
                               r2_random=r2(Y[te], predict(X[te], W)),
                               r2_contiguous=probe_r2(X, Y, ctr, cte),
                               r2_heldout_seq=(r2(Y, predict(X, prev[l])) if prev else np.nan))
                    for name, Yc in ctl.items():
                        rec[f"r2_{name}"] = probe_r2(X, Yc, tr, te)
                    probe_rows.append(rec)
                prev = weights

                # Decoded beliefs at the best layer of this sequence, for the geometry figures.
                best = max(layers, key=lambda l: probe_rows[-lm.n_layers + l]["r2_random"])
                key = f"{fam.name}|{fam.label(p)}|{seed}"
                geometry[key + "|pred"] = predict(acts[best][te], weights[best]).float().cpu().numpy()
                geometry[key + "|true"] = B[win][te]
                geometry[key + "|layer"] = np.array(best)
                del acts, final
                torch.cuda.empty_cache()
                print(f"{fam.name} ({fam.label(p)}) seed {seed}: KL {row['kl_model']:.4f}, best layer {best}, "
                      f"R² {probe_rows[-lm.n_layers + best]['r2_random']:.3f}, {time.time() - t0:.0f} s", flush=True)

            pd.DataFrame(kl_rows).to_csv(out / "kl.csv", index=False)
            pd.DataFrame(probe_rows).to_csv(out / "probes.csv", index=False)
            np.savez_compressed(out / "geometry.npz", **geometry)


if __name__ == "__main__":
    main()
