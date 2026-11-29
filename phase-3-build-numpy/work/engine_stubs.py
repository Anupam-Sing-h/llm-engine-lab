#!/usr/bin/env python3
"""engine_stubs.py — your Phase 3 workspace.

Skeleton of the NumPy engine. Every NotImplementedError is a milestone in
STEPS.md. Docstrings describe the contract; read STEPS.md for method.

Rules: fill these in yourself; open reference/nano_engine.py only AFTER
attempting a milestone, to compare. The tensor order in load_checkpoint comes
from phase-0-foundations/02-transformer-anatomy.md section 6 — keep that doc
open while writing M0.
"""
import argparse
import os
import sys
import time

import numpy as np

RMS_EPS = 1e-5
CHECKPOINT_MAGIC = 20240326
BOS, EOS = 1, 2


# ===== M1: elementwise helpers ================================================

def gelu(x):
    """Tanh-approximation GELU. (Which nonlinearity do tinyllamas use: this or
    SiLU? Get this wrong and M4 passes with degraded similarity that you'll
    chase for an hour.)"""
    raise NotImplementedError


def rmsnorm(x, g):
    """x / sqrt(mean(x^2) + RMS_EPS) * g"""
    raise NotImplementedError


def softmax(x):
    """Stable softmax: subtract the max first."""
    raise NotImplementedError


# ===== M0: checkpoint loader ==================================================

def load_checkpoint(path):
    """Read header (magic + 7 int32 config), then every tensor in file order:
    emb, rms_att, wq, wk, wv, wo, rms_ffn, w1, w2, w3, rms_final, rope_re,
    rope_im, and wcls only if not weight-tied.

    All matmul weights stored (out, in) so that y = W @ x.
    Return (C, w) where C is a dict of the 7 config values.
    Acceptance (M0): byte-count check — floats read + 36 header bytes == size.
    """
    raise NotImplementedError


# ===== M5: tokenizer ==========================================================

def load_vocab(path):
    """vocab.bin: 256-byte header, then per token {float32 score, uint32 len,
    len bytes}. Return (vocab, btoi) where vocab is a list of BYTES per id and
    btoi maps bytes -> id. Work in bytes, not str — this is deliberate."""
    raise NotImplementedError


def encode(text, btoi, max_token_len=27):
    """Greedy longest-match. Prepend BOS. Unknown byte -> skip it (never loop
    forever). Bound candidate length by the vocab's longest entry."""
    raise NotImplementedError


def make_decoder(vocab):
    """Return decode(token) -> str. Handle BOS/EOS. Multi-byte UTF-8 fragments
    must be held in a pending buffer until the bytes form a complete sequence —
    the run.c trick. Test with 'héllo'."""
    raise NotImplementedError


# ===== M3/M4: forward pass ====================================================

class Engine:
    def __init__(self, C, w):
        self.C, self.w = C, w
        self.hs = C['dim'] // C['n_heads']
        self.kv_dim = C['n_kv_heads'] * self.hs
        # allocate the two caches: (n_layers, seq_len, kv_dim)
        raise NotImplementedError
        self.pos = 0

    def rope(self, x, n_heads):
        """Rotate (even, odd) pairs per head using rope_re/rope_im at self.pos."""
        raise NotImplementedError

    def forward(self, token):
        """One token -> logits (V,). Follow the Phase 0 doc 02 diagram exactly:
        embedding; per layer: rmsnorm, q/k/v, rope, cache write, per-head
        attention over [0..pos] (inclusive!), wo, residual, rmsnorm, gated FFN,
        residual; final rmsnorm; classifier.
        The two residual adds are the #1 porting bug. The inclusive cache slice
        is the #2. Both are in STEPS.md acceptance tests — run them."""
        raise NotImplementedError


# ===== M6: sampling ===========================================================

def sample(logits, temperature, topp, rng):
    """Greedy if temperature <= 0. Otherwise: divide logits by temperature,
    softmax, top-p with the crossing entry INCLUDED (see STEPS.md M6 and
    phase-2 doc 03 for why the crossing entry matters)."""
    raise NotImplementedError


# ===== generate loop + CLI (complete — should not need edits) ================

def run(args):
    C, w = load_checkpoint(args.model)
    vocab, btoi = load_vocab(args.vocab)
    rng = np.random.default_rng(args.seed)
    engine = Engine(C, w)
    decode = make_decoder(vocab)

    tokens = encode(args.prompt, btoi)
    n_forced = len(tokens) - 1
    total = n_forced + args.steps

    t0, n_printed = time.perf_counter(), 0
    token = tokens[0]
    for i in range(total):
        logits = engine.forward(token)
        if engine.pos + 1 >= C['seq_len']:
            break
        engine.pos += 1

        if args.probe and i == n_forced - 1:
            top = np.argsort(logits)[::-1][:5]
            print('\ntop5 logits after prompt:', file=sys.stderr)
            for t in top:
                label = vocab[t].decode('utf-8', errors='replace')
                print(f"  id={t} {label!r:14} logit={logits[t]:.3f}", file=sys.stderr)

        if i < n_forced:
            nxt = tokens[1 + i]
        else:
            nxt = sample(logits, args.temperature, args.topp, rng)

        token = nxt
        if nxt == EOS:
            break
        piece = decode(nxt)
        if piece:
            print(piece, end='', flush=True)
            n_printed += 1

    dt = time.perf_counter() - t0
    print()
    if n_printed:
        print(f"[{n_printed} tok in {dt:.2f}s = {n_printed / dt:.1f} tok/s]",
              file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description='nano_engine: your NumPy llama2.c')
    p.add_argument('-m', '--model', default='stories15M.bin')
    p.add_argument('-z', '--vocab', default='vocab.bin')
    p.add_argument('-p', '--prompt', default='')
    p.add_argument('-n', '--steps', type=int, default=256)
    p.add_argument('-t', '--temperature', type=float, default=1.0)
    p.add_argument('--topp', type=float, default=0.9)
    p.add_argument('-s', '--seed', type=int, default=42)
    p.add_argument('--probe', action='store_true')
    run(p.parse_args())


if __name__ == '__main__':
    main()
