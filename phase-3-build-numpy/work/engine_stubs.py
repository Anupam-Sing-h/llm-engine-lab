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
BOS, EOS = 1, 2


# ===== M1: elementwise helpers ================================================

def silu(x):
    """SiLU gate for Stories15M."""
    raise NotImplementedError


def rmsnorm(x, g):
    """x / sqrt(mean(x^2) + RMS_EPS) * g"""
    raise NotImplementedError


def softmax(x):
    """Stable softmax: subtract the max first."""
    raise NotImplementedError


# ===== M0: checkpoint loader ==================================================

def load_checkpoint(path):
    """Read seven little-endian int32s, then the FP32 tensors in file order:
    emb, rms_att, wq, wk, wv, wo, rms_ffn, w1, w2, w3, rms_final, rope_re,
    rope_im, and wcls only if not weight-tied.

    All matmul weights stored (out, in) so that y = W @ x.
    The sign of the vocab count gives tying. Return its magnitude in C.
    Return (C, w) with seven config values and weights. Count 28 header bytes.
    """
    raise NotImplementedError


# ===== M5: tokenizer ==========================================================

def load_vocab(path, vocab_size):
    """Read tokenizer.bin's 4-byte max piece length and vocab_size records.
    Each record has a float32 score, int32 length, and raw piece bytes.
    Return (vocab, btoi, scores) with pieces and scores indexed by ID and
    btoi mapping piece bytes to IDs.
    """
    raise NotImplementedError


def encode(text, vocab, btoi, scores):
    """Prepend BOS and the dummy space for nonempty text. Use UTF-8 code
    points, byte fallback, and highest-score adjacent merges. Break ties left.
    """
    raise NotImplementedError


def make_decoder(vocab):
    """Return decode(previous, token) -> str. Strip one dummy space after BOS
    and assemble UTF-8 from byte-fallback pieces. Test with 'héllo 🧪'.
    """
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
        """Rotate (even, odd) pairs per head using the frequencies in run.c."""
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
    apply softmax, and sample. For 0 < topp < 1, keep the crossing entry.
    """
    raise NotImplementedError


# ===== generate loop + CLI (complete — should not need edits) ================

def run(args):
    C, w = load_checkpoint(args.model)
    vocab, btoi, scores = load_vocab(args.vocab, C['vocab_size'])
    rng = np.random.default_rng(args.seed)
    engine = Engine(C, w)
    decode = make_decoder(vocab)

    tokens = encode(args.prompt, vocab, btoi, scores)
    n_forced = len(tokens) - 1
    total = C['seq_len'] if args.steps == 0 else min(args.steps, C['seq_len'])

    t0, steps_done = time.perf_counter(), 0
    token = tokens[0]
    for pos in range(total):
        engine.pos = pos
        logits = engine.forward(token)
        steps_done += 1

        if args.probe and pos == n_forced:
            top = np.argsort(logits)[::-1][:5]
            print('\ntop5 logits after prompt:', file=sys.stderr)
            for t in top:
                label = vocab[t].decode('utf-8', errors='replace')
                print(f"  id={t} {label!r:14} logit={logits[t]:.3f}", file=sys.stderr)

        if pos < n_forced:
            nxt = tokens[pos + 1]
        else:
            nxt = sample(logits, args.temperature, args.topp, rng)

        if nxt == BOS:
            break
        piece = decode(token, nxt)
        token = nxt
        if piece:
            print(piece, end='', flush=True)

    dt = time.perf_counter() - t0
    print()
    if steps_done:
        print(f"[{steps_done} forward steps in {dt:.2f}s = {steps_done / dt:.1f} steps/s]",
              file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description='nano_engine: your NumPy llama2.c')
    p.add_argument('-m', '--model', default='stories15M.bin')
    p.add_argument('-z', '--vocab', '--tokenizer', default='tokenizer.bin')
    p.add_argument('-p', '--prompt', default='')
    p.add_argument('-n', '--steps', type=int, default=256,
                   help='total forward steps including prompt (0 uses full context)')
    p.add_argument('-t', '--temperature', type=float, default=1.0)
    p.add_argument('--topp', type=float, default=0.9)
    p.add_argument('-s', '--seed', type=int, default=42)
    p.add_argument('--probe', action='store_true')
    args = p.parse_args()
    if args.steps < 0 or args.seed < 0:
        p.error('steps and seed must be nonnegative')
    if not 0 <= args.topp <= 1:
        p.error('top-p must be in [0, 1]')
    run(args)


if __name__ == '__main__':
    main()
