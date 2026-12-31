"""Patching and steering of the belief subspace (Balcells et al. 2026, Section 6.2 (b), Figure 7),
with the edit-direction comparison of this repository.

For each sequence, the encoder and the embedding of every layer are fit on the training rows of
the analysis window. The prefix before the last K = max(k) tokens runs once with the KV cache, and
each edit is a K-token pass on a copy of that cache. The prediction at the measurement position
is scored by the KL from the target belief's NTP and from the true belief's NTP. See
bic/interventions.py for the definitions of the conditions and the edit rules.

After every edit the residual stream at the measurement position is read out with the probe
(encoder) of the edited layer and with the probe of the last layer. The distance of each readout
from the target belief and from the true belief (L1 distance on the simplex) shows whether an edit
moved the decoded belief, separately from whether it moved the prediction.

Outputs: results/<model>/interventions_<scope>.csv with one row per (sequence, measurement
position, layer, k, rule, condition) and one unedited row per measurement position.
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
from bic.interventions import CONDITIONS, LayerMaps, targets  # noqa: E402
from bic.model import LM, full_vocab_kl  # noqa: E402
from bic.probes import split  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module  # noqa: E402

hmm_list = import_module("01_collect").hmm_list

PAPER_RULES = ("patch", "steer")
EXTENSION_RULES = ("probe_dir", "random_dir")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--families", nargs="+", default=list(configs.FAMILIES))
    ap.add_argument("--scope", choices=["representative", "rest", "all"], default="representative")
    ap.add_argument("--n_seeds", type=int, default=configs.N_SEEDS)
    ap.add_argument("--seq_len", type=int, default=configs.SEQ_LEN)
    ap.add_argument("--window_start", type=int, default=configs.WINDOW_START)
    ap.add_argument("--k", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="default: every layer")
    ap.add_argument("--n_measure", type=int, default=3,
                    help="measurement positions per sequence (1 in the paper)")
    ap.add_argument("--rules", nargs="+", default=list(PAPER_RULES + EXTENSION_RULES))
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    out = Path(args.out) / args.model.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    lm = LM(args.model, dtype=args.dtype)
    layers = args.layers or list(range(lm.n_layers))
    K = max(args.k)
    rows = []

    last = lm.n_layers - 1
    fit_layers = sorted(set(layers) | {last})
    for fam, p in hmm_list(args.scope, args.families):
        T = fam.matrices(p)
        M = hmm.emission_matrix(T)
        seqs = [hmm.sample(T, args.seq_len, s) for s in range(args.n_seeds)]
        bels = [hmm.beliefs(T, s) for s in seqs]
        for seed in range(args.n_seeds):
            t0 = time.time()
            donor = (seed + 1) % args.n_seeds
            tokens, B = seqs[seed], bels[seed]
            win = np.arange(args.window_start, args.seq_len)
            ids, pos, letter_ids = lm.encode(tokens, fam.letters)
            acts, _, _ = lm.run(ids, fit_layers, pos[win], chunk=args.chunk)
            tr, te = split(len(win), configs.TRAIN_FRAC, seed)
            Btr = torch.as_tensor(B[win][tr], device=lm.device)
            maps = {l: LayerMaps(acts[l][tr], Btr) for l in fit_layers}
            del acts
            torch.cuda.empty_cache()

            # Measurement positions: held-out window positions spread over the window, the last
            # one first (Balcells et al. use the last one only).
            held = np.sort(win[te])
            picks = np.unique(np.linspace(len(held) - 1, 0, args.n_measure, endpoint=False).astype(int))
            for i in held[picks]:
                i = int(i)
                mp = int(pos[i])
                prefix = mp - K + 1
                tail_ids = ids[:, prefix: mp + 1]
                _, _, cache = lm.run(ids[:, :prefix], [], np.array([], dtype=int), chunk=args.chunk)
                rd = {}
                clean = lm.tail(tail_ids, cache, read_layers=[last], read=rd)
                logq = lm.letter_logprobs(clean, letter_ids)[0]
                p_true = B[i] @ M
                base = dict(family=fam.name, param=fam.label(p), seed=seed, position=i)
                rows.append(dict(base, layer=-1, k=0, rule="none", condition="unedited",
                                 kl_target=np.nan, kl_true=float(full_vocab_kl(p_true, logq)),
                                 read_last_to_true=float(np.abs(
                                     maps[last].decode(rd[last])[0].cpu().numpy() - B[i]).sum())))
                rng = np.random.default_rng(seed * 1000 + i)
                for k in args.k:
                    tg = targets(T, B, seqs[donor], bels[donor], i, k, rng)
                    rows_k = np.arange(K - k, K)
                    b_true = torch.as_tensor(B[i - k + 1: i + 1], device=lm.device, dtype=torch.float32)
                    for cond in CONDITIONS:
                        b_tgt = torch.as_tensor(tg[cond], device=lm.device, dtype=torch.float32)
                        # The random condition is scored against the past-inconsistent target.
                        score_b = tg["past_inconsistent"] if cond == "random" else tg[cond]
                        p_tgt = score_b[-1] @ M
                        # Reference without an edit: the distance of the unedited prediction from
                        # the same target, which an edit has to reduce to count as a move.
                        dec0 = maps[last].decode(rd[last])[0].cpu().numpy()
                        rows.append(dict(base, layer=-1, k=k, rule="none", condition=cond,
                                         kl_target=float(full_vocab_kl(p_tgt, logq)),
                                         kl_true=float(full_vocab_kl(p_true, logq)),
                                         read_last_to_target=float(np.abs(dec0 - score_b[-1]).sum()),
                                         read_last_to_true=float(np.abs(dec0 - B[i]).sum())))
                        for l in layers:
                            for rule in args.rules:
                                fn = (lambda h, l=l, rule=rule:
                                      maps[l].edit(rule, h, b_tgt, b_true, rng))
                                rd = {}
                                h = lm.tail(tail_ids, cache, edit=(l, rows_k, fn),
                                            read_layers=sorted({l, last}), read=rd)
                                lq = lm.letter_logprobs(h, letter_ids)[0]
                                rec = dict(base, layer=l, k=k, rule=rule, condition=cond,
                                           kl_target=float(full_vocab_kl(p_tgt, lq)),
                                           kl_true=float(full_vocab_kl(p_true, lq)))
                                for where, ll in (("edited", l), ("last", last)):
                                    dec = maps[ll].decode(rd[ll])[0].cpu().numpy()
                                    rec[f"read_{where}_to_target"] = float(np.abs(dec - score_b[-1]).sum())
                                    rec[f"read_{where}_to_true"] = float(np.abs(dec - B[i]).sum())
                                rows.append(rec)
                del cache
                torch.cuda.empty_cache()
            print(f"{fam.name} ({fam.label(p)}) seed {seed}: {time.time() - t0:.0f} s", flush=True)
            pd.DataFrame(rows).to_csv(out / f"interventions_{args.scope}.csv", index=False)


if __name__ == "__main__":
    main()
