"""Model loading, prompt formatting, residual-stream extraction, and next-token probabilities.

A sequence is written as space-separated letters (" F Q V F ..."), so that every HMM token is one
model token (Balcells et al. 2026, Section 3). The residual stream at layer l is the output of
decoder block l. Long sequences run in chunks with the KV cache, which gives the same activations
as one full pass because attention is causal.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class LM:
    """A causal language model with uniform access to its decoder blocks and unembedding."""

    def __init__(self, name: str, dtype: str = "float16", device: str = "cuda"):
        self.name = name
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(
            name, dtype=getattr(torch, dtype), device_map=device).eval()
        self.layers = _decoder_layers(self.model)
        self.n_layers = len(self.layers)
        self.W_U = self.model.get_output_embeddings().weight
        cfg = getattr(self.model.config, "text_config", self.model.config)
        self.softcap = getattr(cfg, "final_logit_softcapping", None)

    # ------------------------------------------------------------------ tokens
    def encode(self, tokens: np.ndarray, letters: tuple) -> tuple[torch.Tensor, np.ndarray, list[int]]:
        """Token ids of the prompt, the model position of every HMM token, and the model id of
        every letter. Raises if the tokenizer does not give one model token per HMM token."""
        prompt = " " + " ".join(letters[t] for t in tokens)
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids
        letter_ids = [self.tok.encode(" " + a, add_special_tokens=False)[-1] for a in letters]
        is_letter = np.isin(ids[0].numpy(), letter_ids)
        pos = np.flatnonzero(is_letter)
        if len(pos) != len(tokens):
            raise ValueError(f"{len(pos)} letter positions for {len(tokens)} HMM tokens")
        return ids, pos, letter_ids

    # --------------------------------------------------------------- forward
    def _decoder(self):
        return self.model.get_decoder()

    @torch.no_grad()
    def run(self, ids: torch.Tensor, layers: list[int], positions: np.ndarray,
            chunk: int = 4096, cache=None, start: int = 0) -> tuple[dict, torch.Tensor, object]:
        """One pass over `ids` in chunks. Returns the residual stream at `layers` and `positions`
        (float32, on the GPU), the final hidden state at `positions`, and the KV cache. `start`
        is the absolute position of ids[:, 0] when a cache from an earlier pass is given."""
        want = np.asarray(positions)
        acts = {l: [] for l in layers}
        final = []
        for a in range(0, ids.shape[1], chunk):
            b = min(a + chunk, ids.shape[1])
            rows = want[(want >= start + a) & (want < start + b)] - (start + a)
            store = {}
            with _capture(self.layers, layers if len(rows) else [], store):
                out = self._decoder()(ids[:, a:b].to(self.device), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            if len(rows):
                r = torch.as_tensor(rows, device=self.device)
                for l in layers:
                    acts[l].append(store[l][0, r].float())
                final.append(out.last_hidden_state[0, r].float())
            del out, store
        acts = {l: torch.cat(v) for l, v in acts.items() if v}
        return acts, (torch.cat(final) if final else None), cache

    @torch.no_grad()
    def tail(self, ids: torch.Tensor, cache, edit=None, read_layers=None, read=None) -> torch.Tensor:
        """Final hidden state at the last position after a pass of `ids` on a copy of `cache`.
        `edit` is (layer, rows, fn): fn(h_rows) returns the new residual stream at `rows`. When
        `read` is a dict, the residual stream at the last position of every layer in `read_layers`
        is written to it, after the edit."""
        c = copy.deepcopy(cache)
        hooks = []
        if edit is not None:
            layer, rows, fn = edit

            def hook(module, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h[0, rows] = fn(h[0, rows].float()).to(h.dtype)
            hooks.append(self.layers[layer].register_forward_hook(hook))
        for l in (read_layers or []):
            def grab(module, inp, out, l=l):
                h = out[0] if isinstance(out, tuple) else out
                read[l] = h[0, -1:].float().clone()
            hooks.append(self.layers[l].register_forward_hook(grab))
        try:
            out = self._decoder()(ids.to(self.device), past_key_values=c, use_cache=True)
        finally:
            for h in hooks:
                h.remove()
        return out.last_hidden_state[0, -1:].float()

    # ---------------------------------------------------------------- output
    @torch.no_grad()
    def letter_logprobs(self, h: torch.Tensor, letter_ids: list[int], block: int = 512) -> np.ndarray:
        """Log-probabilities of the letters under the softmax over the full vocabulary, for each
        row of the final hidden state h. The mass outside the letters is 1 - sum(exp(.))."""
        W = self.W_U.float()
        out = []
        for a in range(0, h.shape[0], block):
            logits = h[a:a + block].float() @ W.T
            if self.softcap:
                logits = torch.tanh(logits / self.softcap) * self.softcap
            out.append(torch.log_softmax(logits, dim=-1)[:, letter_ids].double().cpu())
        return torch.cat(out).numpy()


def full_vocab_kl(p_true: np.ndarray, logq: np.ndarray) -> np.ndarray:
    """KL(p_true || q) with p_true on the HMM tokens and q the model's full-vocabulary distribution."""
    p = np.clip(p_true, 1e-12, None)
    return (p * (np.log(p) - logq)).sum(axis=-1)


def _decoder_layers(model) -> torch.nn.ModuleList:
    cfg = getattr(model.config, "text_config", model.config)
    for _, m in model.get_decoder().named_modules():
        if isinstance(m, torch.nn.ModuleList) and len(m) == cfg.num_hidden_layers:
            return m
    raise RuntimeError("decoder layers not found")


@contextmanager
def _capture(blocks, layers, store):
    hooks = []
    for l in layers:
        def fn(module, inp, out, l=l):
            store[l] = out[0] if isinstance(out, tuple) else out
        hooks.append(blocks[l].register_forward_hook(fn))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()
