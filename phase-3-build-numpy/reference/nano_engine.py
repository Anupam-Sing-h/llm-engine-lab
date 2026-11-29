#!/usr/bin/env python3
"""nano_engine.py — reference NumPy implementation of the llama2.c forward pass.

Mirrors run.c (karpathy/llama2.c): legacy .bin checkpoint, vocab.bin tokenizer,
greedy longest-match encode, temperature + top-p sampling, precomputed RoPE tables.

Differences from run.c you should be able to explain:
  * fp32 throughout — run.c quantizes matmul weights to int8 at load
  * dictionary-based vocab lookup — run.c binary-searches a sorted copy
  * everything else is the same math in a different voice

Usage:
    python3 nano_engine.py -m stories15M.bin -z vocab.bin -p "One day" -n 200 -t 0.8
    python3 nano_engine.py -m stories15M.bin -z vocab.bin -p "One day" --probe   # top-5 logits
"""
import argparse
import os
import sys
import time

import numpy as np

RMS_EPS = 1e-5
CHECKPOINT_MAGIC = 20240326
BOS, EOS = 1, 2


# ----------------------------------------------------------------------------
# Elementwise helpers (M1)
# ----------------------------------------------------------------------------

def gelu(x):
    """Llama-1 style GELU, tanh approximation — the nonlinearity tinyllamas were
    trained with. Llama 2+ uses SiLU: x * sigmoid(x). Know which model uses which."""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def rmsnorm(x, g):
    """y = x / sqrt(mean(x^2) + eps) * g"""
    return x / np.sqrt(np.mean(x * x) + RMS_EPS) * g


def softmax(x):
    """Numerically stable: subtract the max before exponentiating."""
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


# ----------------------------------------------------------------------------
# Checkpoint loading (M0) — the tensor order IS the file format.
# Header: magic (uint32), then 7 int32s:
#   dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len
# Then, in order, fp32 tensors:
#   emb (V, dim)                     rms_att (L, dim)
#   wq (L, dim, dim)                 wk (L, kv_dim, dim)
#   wv (L, kv_dim, dim)              wo (L, dim, dim)
#   rms_ffn (L, dim)
#   w1 (L, hidden, dim)              w2 (L, dim, hidden)     w3 (L, hidden, dim)
#   rms_final (dim)
#   rope_re (seq, hs/2)              rope_im (seq, hs/2)
#   [wcls (V, dim) — only present if weights are NOT tied]
# All matmul weights are stored (out, in): y = W @ x.
# ----------------------------------------------------------------------------

def load_checkpoint(path):
    f = open(path, 'rb')

    def take(*shape):
        n = 1
        for s in shape:
            n *= s
        buf = np.fromfile(f, dtype=np.float32, count=n)
        if buf.size != n:
            raise ValueError(f"checkpoint truncated: wanted {n} floats, got {buf.size}")
        return buf.reshape(shape)

    magic = np.fromfile(f, dtype=np.uint32, count=1)[0]
    if magic != CHECKPOINT_MAGIC:
        raise ValueError(f"bad magic {magic}: not a llama2.c checkpoint")

    cfg = np.fromfile(f, dtype=np.int32, count=7)
    C = {
        'dim': int(cfg[0]), 'hidden_dim': int(cfg[1]), 'n_layers': int(cfg[2]),
        'n_heads': int(cfg[3]), 'n_kv_heads': int(cfg[4]), 'vocab_size': int(cfg[5]),
        'seq_len': int(cfg[6]),
    }
    L, dim, V = C['n_layers'], C['dim'], C['vocab_size']
    hidden, seq = C['hidden_dim'], C['seq_len']
    hs = dim // C['n_heads']            # head size
    kv_dim = C['n_kv_heads'] * hs       # per-layer K/V width

    w = {}
    w['emb']       = take(V, dim)
    w['rms_att']   = take(L, dim)
    w['wq']        = take(L, dim, dim)
    w['wk']        = take(L, kv_dim, dim)
    w['wv']        = take(L, kv_dim, dim)
    w['wo']        = take(L, dim, dim)
    w['rms_ffn']   = take(L, dim)
    w['w1']        = take(L, hidden, dim)
    w['w2']        = take(L, dim, hidden)
    w['w3']        = take(L, hidden, dim)
    w['rms_final'] = take(dim)
    w['rope_re']   = take(seq, hs // 2)   # precomputed rotary tables
    w['rope_im']   = take(seq, hs // 2)

    # Weight tying: classifier block present only in untied checkpoints.
    pos = f.tell()
    f.seek(0, os.SEEK_END)
    end = f.tell()
    f.seek(pos)
    if end - pos >= V * dim * 4:
        w['wcls'] = take(V, dim)
    else:
        w['wcls'] = w['emb']
    f.close()
    return C, w


# ----------------------------------------------------------------------------
# Tokenizer (M5) — vocab.bin: 256-byte header, then per token:
#   float32 score, uint32 len, len bytes. 32000 entries.
# ----------------------------------------------------------------------------

def load_vocab(path):
    f = open(path, 'rb')
    f.seek(256)  # skip header
    vocab = []   # raw bytes per id
    scores = []  # unused at encode time; run.c stores them too
    while True:
        s = np.fromfile(f, dtype=np.float32, count=1)
        if s.size == 0:
            break
        n = np.fromfile(f, dtype=np.uint32, count=1)[0]
        b = f.read(int(n))
        if len(b) != n:
            raise ValueError("vocab file truncated")
        vocab.append(b)
        scores.append(float(s[0]))
    f.close()
    btoi = {b: i for i, b in enumerate(vocab)}
    return vocab, btoi


def encode(text, btoi, max_token_len=27):
    """Greedy longest-match 'fake BPE'. Works on BYTES (not str) so any input
    round-trips; unknown bytes are skipped one at a time, like run.c."""
    data = text.encode('utf-8')
    tokens = [BOS]
    i = 0
    best = min(max((len(b) for b in btoi), default=1), max_token_len)
    while i < len(data):
        for n in range(min(best, len(data) - i), 0, -1):
            piece = bytes(data[i:i + n])
            if piece in btoi:
                tokens.append(btoi[piece])
                i += n
                break
        else:
            i += 1  # skip a byte the vocab can't match
    return tokens


def make_decoder(vocab):
    """run.c's pending-buffer trick: some tokens are fragments of multi-byte
    UTF-8, so hold bytes back until they form a complete sequence."""
    buf = bytearray()

    def decode(token):
        if token == BOS:
            return ''
        if token == EOS:
            return '</s>'
        buf.extend(vocab[token])
        s = bytes(buf)
        try:
            buf.clear()
            return s.decode('utf-8')
        except UnicodeDecodeError:
            pass
        # flush the longest valid prefix, keep the tail pending
        for k in range(len(s) - 1, 0, -1):
            try:
                text = s[:k].decode('utf-8')
                del buf[:k]
                return text
            except UnicodeDecodeError:
                continue
        return ''
    return decode


# ----------------------------------------------------------------------------
# Forward pass (M3/M4) — one token at a time, KV cache in Engine.
# ----------------------------------------------------------------------------

class Engine:
    def __init__(self, C, w):
        self.C, self.w = C, w
        self.hs = C['dim'] // C['n_heads']
        self.kv_dim = C['n_kv_heads'] * self.hs
        self.kcache = np.zeros((C['n_layers'], C['seq_len'], self.kv_dim), dtype=np.float32)
        self.vcache = np.zeros_like(self.kcache)
        self.pos = 0

    def rope(self, x, n_heads):
        """Rotate (even, odd) pairs of each head by the precomputed angle at
        self.pos. x: (n_heads * hs,) — same math as run.c's inline loops."""
        re = self.w['rope_re'][self.pos]   # (hs/2,)
        im = self.w['rope_im'][self.pos]
        x = x.reshape(n_heads, self.hs)
        x0, x1 = x[:, 0::2], x[:, 1::2]    # pair components
        r0 = x0 * re - x1 * im
        r1 = x0 * im + x1 * re
        x[:, 0::2], x[:, 1::2] = r0, r1
        return x.reshape(-1)

    def forward(self, token):
        C, w = self.C, self.w
        hs = self.hs
        x = w['emb'][token].astype(np.float32).copy()

        for l in range(C['n_layers']):
            # ---- attention block
            xb = rmsnorm(x, w['rms_att'][l])
            q = w['wq'][l] @ xb
            k = w['wk'][l] @ xb
            v = w['wv'][l] @ xb
            q = self.rope(q, C['n_heads'])
            k = self.rope(k, C['n_kv_heads'])
            self.kcache[l, self.pos] = k          # the cache write
            self.vcache[l, self.pos] = v

            xb2 = np.empty(C['dim'], dtype=np.float32)
            gqa = C['n_heads'] // C['n_kv_heads']  # 1 when n_kv == n_heads
            for h in range(C['n_heads']):
                hkv = h // gqa
                qh = q[h * hs:(h + 1) * hs]
                keys = self.kcache[l, :self.pos + 1, hkv * hs:(hkv + 1) * hs]
                att = softmax(keys @ qh / np.sqrt(hs))    # scores over 0..pos
                xb2[h * hs:(h + 1) * hs] = att @ self.vcache[l, :self.pos + 1,
                                                             hkv * hs:(hkv + 1) * hs]
            x = x + w['wo'][l] @ xb2             # residual #1

            # ---- FFN block (gated, three matmuls)
            xb = rmsnorm(x, w['rms_ffn'][l])
            x = x + w['w2'][l] @ (gelu(w['w1'][l] @ xb) * (w['w3'][l] @ xb))  # residual #2

        x = rmsnorm(x, w['rms_final'])
        return w['wcls'] @ x                    # logits (V,)


# ----------------------------------------------------------------------------
# Sampling (M6) — temperature, then top-p with the crossing entry included.
# ----------------------------------------------------------------------------

def sample(logits, temperature, topp, rng):
    if temperature <= 0.0:                       # greedy
        return int(np.argmax(logits))
    probs = softmax(logits / temperature)
    if topp <= 0.0 or topp >= 1.0:
        return int(np.searchsorted(np.cumsum(probs), rng.random()))
    order = np.argsort(probs)[::-1]             # descending
    sorted_p = probs[order]
    cutoff = int(np.searchsorted(np.cumsum(sorted_p), topp)) + 1  # keep the crossing entry
    kept = sorted_p[:cutoff] / np.sum(sorted_p[:cutoff])
    i = int(np.searchsorted(np.cumsum(kept), rng.random()))
    return int(order[i])


# ----------------------------------------------------------------------------
# Generate loop + CLI
# ----------------------------------------------------------------------------

def run(args):
    C, w = load_checkpoint(args.model)
    vocab, btoi = load_vocab(args.vocab)
    rng = np.random.default_rng(args.seed)
    engine = Engine(C, w)
    decode = make_decoder(vocab)

    tokens = encode(args.prompt, btoi)
    n_forced = len(tokens) - 1                  # prompt tokens beyond BOS
    total = n_forced + args.steps

    t0, n_printed = time.perf_counter(), 0
    token = tokens[0]                           # BOS
    for i in range(total):
        logits = engine.forward(token)
        if engine.pos + 1 >= C['seq_len']:
            break
        engine.pos += 1

        if i == n_forced - 1 or (n_forced == 0 and i == 0):
            if args.probe:                      # the Phase 3 cross-check tool
                top = np.argsort(logits)[::-1][:5]
                print('\ntop5 logits after prompt:', file=sys.stderr)
                for t in top:
                    label = vocab[t].decode('utf-8', errors='replace')
                    print(f"  id={t} {label!r:14} logit={logits[t]:.3f}", file=sys.stderr)

        if i < n_forced:
            nxt = tokens[1 + i]                 # still consuming the prompt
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
    p = argparse.ArgumentParser(description='nano_engine: NumPy llama2.c reference')
    p.add_argument('-m', '--model', default='stories15M.bin')
    p.add_argument('-z', '--vocab', default='vocab.bin')
    p.add_argument('-p', '--prompt', default='')
    p.add_argument('-n', '--steps', type=int, default=256)
    p.add_argument('-t', '--temperature', type=float, default=1.0)
    p.add_argument('--topp', type=float, default=0.9)
    p.add_argument('-s', '--seed', type=int, default=42)
    p.add_argument('--probe', action='store_true', help='print top-5 logits after prompt')
    run(p.parse_args())


if __name__ == '__main__':
    main()
