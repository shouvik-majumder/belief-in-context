"""Checks the model pipeline on one sequence: tokenizer alignment, time and memory of one chunked
pass, agreement of the chunked pass with a single pass on a short prefix, and the KL of the
prediction on the analysis window.

    python scripts/00_smoke.py --model Qwen/Qwen3.5-4B --seq_len 20000
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bic import configs, hmm  # noqa: E402
from bic.model import LM, full_vocab_kl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
ap.add_argument("--family", default="Mess3")
ap.add_argument("--seq_len", type=int, default=configs.SEQ_LEN)
ap.add_argument("--chunk", type=int, default=4096)
ap.add_argument("--dtype", default="float16")
args = ap.parse_args()

fam = configs.FAMILIES[args.family]
T = fam.matrices(fam.representative)
tokens = hmm.sample(T, args.seq_len, seed=0)
B = hmm.beliefs(T, tokens)
M = hmm.emission_matrix(T)

t0 = time.time()
lm = LM(args.model, dtype=args.dtype)
print(f"loaded {args.model}: {lm.n_layers} layers in {time.time() - t0:.0f} s, "
      f"{torch.cuda.memory_allocated() / 2**30:.1f} GB")

ids, pos, letter_ids = lm.encode(tokens, fam.letters)
print(f"{ids.shape[1]} model tokens, {len(pos)} letter positions, letter ids {letter_ids}")

# Chunked pass against a single pass on the first 2,048 tokens.
short = ids[:, :2048]
spos = pos[pos < 2048][-256:]
a1, f1, _ = lm.run(short, [lm.n_layers // 2], spos, chunk=512)
a2, f2, _ = lm.run(short, [lm.n_layers // 2], spos, chunk=4096)
rel = float((a1[lm.n_layers // 2] - a2[lm.n_layers // 2]).abs().max() / a2[lm.n_layers // 2].abs().max())
print(f"chunked vs single pass, max relative difference at layer {lm.n_layers // 2}: {rel:.2e}")

torch.cuda.reset_peak_memory_stats()
win = np.arange(configs.WINDOW_START, args.seq_len) if args.seq_len > configs.WINDOW_START else np.arange(args.seq_len // 2, args.seq_len)
t0 = time.time()
acts, final, _ = lm.run(ids, list(range(lm.n_layers)), pos[win], chunk=args.chunk)
torch.cuda.synchronize()
print(f"full pass: {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, "
      f"activations {len(acts)} x {tuple(acts[0].shape)}")

logq = lm.letter_logprobs(final, letter_ids)
p_true = B[win] @ M
k = full_vocab_kl(p_true, logq)
print(f"KL(true NTP || model), window mean {k.mean():.4f} nats, off-letter mass {1 - np.exp(logq).sum(1).mean():.4f}")
for kk in (0, 1, 2, 4, 8):
    pk = hmm.suffix_beliefs(T, tokens, win, kk) @ M
    print(f"  {kk}-HMM baseline KL {hmm.kl(p_true, pk).mean():.4f}")
