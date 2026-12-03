#!/usr/bin/env python3
"""FP32 NumPy reference for the legacy llama2.c Stories15M checkpoint."""

import argparse
import codecs
import math
import os
import re
import struct
import sys
import time

import numpy as np

RMS_EPS = np.float32(1e-5)
BOS, EOS = 1, 2
CONFIG_KEYS = ('dim', 'hidden_dim', 'n_layers', 'n_heads', 'n_kv_heads',
               'vocab_size', 'seq_len')
HEADER = struct.Struct('<7i')
TOKEN_HEADER = struct.Struct('<fi')
BYTE_PIECE = re.compile(rb'<0x([0-9a-fA-F]{2})>')


def silu(x):
    """x times sigmoid(x), using a stable sigmoid for large inputs."""
    return x * np.exp(-np.logaddexp(0, -x))


def rmsnorm(x, g):
    """Scale by the reciprocal root mean square, then by g."""
    return g * (x * (np.float32(1) / np.sqrt(np.mean(x * x) + RMS_EPS)))


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def load_checkpoint(path):
    """Map the seven-int legacy layout and return the config and tensor views."""
    with open(path, 'rb') as f:
        header = f.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError("truncated legacy checkpoint header")
        dim, hidden, layers, heads, kv_heads, signed_vocab, seq = HEADER.unpack(header)
        vocab_size = abs(signed_vocab)
        if min(dim, hidden, layers, heads, kv_heads, vocab_size, seq) <= 0:
            raise ValueError("invalid legacy checkpoint dimensions")
        if dim % heads or heads % kv_heads or (dim // heads) % 2:
            raise ValueError("invalid attention head dimensions")
        head_size = dim // heads
        kv_dim = kv_heads * head_size
        shapes = [
            ('emb', (vocab_size, dim)),
            ('rms_att', (layers, dim)),
            ('wq', (layers, dim, dim)),
            ('wk', (layers, kv_dim, dim)),
            ('wv', (layers, kv_dim, dim)),
            ('wo', (layers, dim, dim)),
            ('rms_ffn', (layers, dim)),
            ('w1', (layers, hidden, dim)),
            ('w2', (layers, dim, hidden)),
            ('w3', (layers, hidden, dim)),
            ('rms_final', (dim,)),
            # The pinned C runner skips these two legacy blocks.
            ('rope_re', (seq, head_size // 2)),
            ('rope_im', (seq, head_size // 2)),
        ]
        if signed_vocab < 0:
            shapes.append(('wcls', (vocab_size, dim)))
        count = sum(math.prod(shape) for _, shape in shapes)
        expected = HEADER.size + 4 * count
        actual = os.fstat(f.fileno()).st_size
        if actual != expected:
            raise ValueError(f"legacy checkpoint size: expected {expected}, found {actual} bytes")
        data = np.memmap(f, mode='r', dtype='<f4', offset=HEADER.size, shape=(count,))

    weights = {}
    offset = 0
    for name, shape in shapes:
        end = offset + math.prod(shape)
        weights[name] = data[offset:end].reshape(shape)
        offset = end
    if signed_vocab > 0:
        weights['wcls'] = weights['emb']
    config = dict(zip(CONFIG_KEYS, (dim, hidden, layers, heads, kv_heads, vocab_size, seq)))
    return config, weights


def load_vocab(path, vocab_size):
    """Return (vocab, btoi, scores) from the scored tokenizer.bin."""
    vocab, scores = [], []
    with open(path, 'rb') as f:
        header = f.read(4)
        if len(header) != 4:
            raise ValueError("truncated tokenizer header")
        max_token_length = struct.unpack('<I', header)[0]
        for token in range(vocab_size):
            record = f.read(TOKEN_HEADER.size)
            if len(record) != TOKEN_HEADER.size:
                raise ValueError(f"truncated tokenizer record at ID {token}")
            score, length = TOKEN_HEADER.unpack(record)
            if not 0 <= length <= max_token_length:
                raise ValueError(f"invalid tokenizer piece length at ID {token}")
            piece = f.read(length)
            if len(piece) != length:
                raise ValueError(f"truncated tokenizer piece at ID {token}")
            vocab.append(piece)
            scores.append(score)
        if f.read(1):
            raise ValueError("tokenizer has more entries than the checkpoint vocabulary")
    return vocab, {piece: token for token, piece in enumerate(vocab)}, scores


def encode(text, vocab, btoi, scores):
    """Seed with UTF-8 code points and merge the highest-scoring pair first."""
    if '\0' in text:
        raise ValueError("the upstream tokenizer cannot encode NUL in a prompt")
    tokens = [BOS]
    if text:
        tokens.append(btoi[b' '])
    for char in text:
        data = char.encode('utf-8')
        token = btoi.get(data)
        if token is None:
            tokens.extend(byte + 3 for byte in data)
        else:
            tokens.append(token)

    while True:
        best_score, best_id, best_index = -1e10, None, None
        for index in range(len(tokens) - 1):
            pair = vocab[tokens[index]] + vocab[tokens[index + 1]]
            token = btoi.get(pair)
            if token is not None and scores[token] > best_score:
                best_score, best_id, best_index = scores[token], token, index
        if best_id is None:
            return tokens
        tokens[best_index:best_index + 2] = [best_id]


def make_decoder(vocab):
    """Decode token pieces incrementally, including consecutive fallback bytes."""
    utf8 = codecs.getincrementaldecoder('utf-8')(errors='replace')

    def decode(previous, token):
        piece = vocab[token]
        if previous == BOS and piece.startswith(b' '):
            piece = piece[1:]
        byte_piece = BYTE_PIECE.fullmatch(piece)
        if byte_piece:
            piece = bytes([int(byte_piece[1], 16)])
        # Match the C printer for ASCII controls. Buffer high bytes for UTF-8.
        if len(piece) == 1 and (piece[0] < 32 or piece[0] == 127) and not piece.isspace():
            return ''
        return utf8.decode(piece)

    return decode


class Engine:
    def __init__(self, C, w):
        self.C, self.w = C, w
        self.hs = C['dim'] // C['n_heads']
        self.kv_dim = C['n_kv_heads'] * self.hs
        self.kcache = np.zeros((C['n_layers'], C['seq_len'], self.kv_dim), dtype=np.float32)
        self.vcache = np.zeros_like(self.kcache)
        self.pos = 0
        pairs = np.arange(0, self.hs, 2, dtype=np.float32)
        frequencies = np.float32(1) / np.power(np.float32(10000), pairs / self.hs)
        angles = np.arange(C['seq_len'], dtype=np.float32)[:, None] * frequencies
        self.rope_re, self.rope_im = np.cos(angles), np.sin(angles)

    def rope(self, x, n_heads):
        """Rotate adjacent pairs in each head at the current position."""
        re, im = self.rope_re[self.pos], self.rope_im[self.pos]
        x = x.reshape(n_heads, self.hs)
        even, odd = x[:, 0::2], x[:, 1::2]
        rotated_even = even * re - odd * im
        rotated_odd = even * im + odd * re
        x[:, 0::2], x[:, 1::2] = rotated_even, rotated_odd
        return x.reshape(-1)

    def forward(self, token):
        C, w = self.C, self.w
        if not 0 <= self.pos < C['seq_len']:
            raise ValueError("position is outside the model context")
        if not 0 <= token < C['vocab_size']:
            raise ValueError("token is outside the model vocabulary")
        hs = self.hs
        scale = np.sqrt(np.float32(hs))
        gqa = C['n_heads'] // C['n_kv_heads']
        x = w['emb'][token]

        for layer in range(C['n_layers']):
            xb = rmsnorm(x, w['rms_att'][layer])
            q = self.rope(w['wq'][layer] @ xb, C['n_heads'])
            k = self.rope(w['wk'][layer] @ xb, C['n_kv_heads'])
            v = w['wv'][layer] @ xb
            self.kcache[layer, self.pos] = k
            self.vcache[layer, self.pos] = v

            attention = np.empty(C['dim'], dtype=np.float32)
            prefix = slice(self.pos + 1)
            for head in range(C['n_heads']):
                kv_head = head // gqa
                query = slice(head * hs, (head + 1) * hs)
                kv = slice(kv_head * hs, (kv_head + 1) * hs)
                keys = self.kcache[layer, prefix, kv]
                values = self.vcache[layer, prefix, kv]
                att = softmax(keys @ q[query] / scale)
                attention[query] = att @ values
            x = x + w['wo'][layer] @ attention

            xb = rmsnorm(x, w['rms_ffn'][layer])
            gate = silu(w['w1'][layer] @ xb)
            x = x + w['w2'][layer] @ (gate * (w['w3'][layer] @ xb))

        return w['wcls'] @ rmsnorm(x, w['rms_final'])


def sample(logits, temperature, topp, rng):
    if temperature <= 0:
        return int(np.argmax(logits))
    centered = logits - np.max(logits)
    if temperature < np.finfo(logits.dtype).tiny:
        centered = centered.astype(np.float64)
    # Very small temperatures can send negative scores to -inf.
    with np.errstate(over='ignore'):
        probs = softmax(centered / temperature)
    coin = rng.random()
    if topp <= 0 or topp >= 1 or probs.size == 1:
        cdf = np.cumsum(probs)
        return min(int(np.searchsorted(cdf, coin, side='right')), probs.size - 1)

    cutoff = (1 - topp) / (probs.size - 1)
    candidates = np.flatnonzero(probs >= cutoff)
    if not candidates.size:
        return int(np.argmax(probs))
    order = candidates[np.argsort(-probs[candidates], kind='stable')]
    cdf = np.cumsum(probs[order])
    last = min(int(np.searchsorted(cdf, topp, side='right')), len(order) - 1)
    draw = np.searchsorted(cdf[:last + 1], coin * float(cdf[last]), side='right')
    return int(order[min(int(draw), last)])


def generate(engine, tokens, steps, temperature, topp, rng, probe=None):
    """Yield (previous ID, next ID, forced) for each upstream generation step."""
    seq_len = engine.C['seq_len']
    limit = seq_len if steps == 0 else min(steps, seq_len)
    token = tokens[0]
    for pos in range(limit):
        engine.pos = pos
        logits = engine.forward(token)
        if probe is not None and pos == len(tokens) - 1:
            probe(pos, token, logits)
        forced = pos < len(tokens) - 1
        next_id = tokens[pos + 1] if forced else sample(logits, temperature, topp, rng)
        yield token, next_id, forced
        if next_id == BOS:
            break
        token = next_id


def run(args):
    C, w = load_checkpoint(args.model)
    vocab, btoi, scores = load_vocab(args.vocab, C['vocab_size'])
    tokens = encode(args.prompt, vocab, btoi, scores)
    engine = Engine(C, w)
    decode = make_decoder(vocab)
    rng = np.random.default_rng(args.seed)

    def probe(pos, token, logits):
        top = np.argsort(-logits, kind='stable')[:5]
        print(f"top-5 logits after prompt (pos={pos}, input={token}):", file=sys.stderr)
        for token_id in top:
            label = vocab[token_id].decode('utf-8', errors='replace')
            print(f"  id={token_id} {label!r:14} logit={logits[token_id]:.7f}", file=sys.stderr)

    start = time.perf_counter()
    count = 0
    for previous, token, _ in generate(engine, tokens, args.steps, args.temperature,
                                        args.topp, rng, probe if args.probe else None):
        count += 1
        if token != BOS:
            print(decode(previous, token), end='', flush=True)
    print()
    if count:
        elapsed = time.perf_counter() - start
        print(f"[{count} forward steps in {elapsed:.3f}s = {count / elapsed:.1f} steps/s]",
              file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description='NumPy llama2.c FP32 reference')
    parser.add_argument('-m', '--model', default='stories15M.bin')
    parser.add_argument('-z', '--vocab', '--tokenizer', default='tokenizer.bin')
    parser.add_argument('-p', '--prompt', default='')
    parser.add_argument('-n', '--steps', type=int, default=256,
                        help='total forward steps including prompt (0 uses full context)')
    parser.add_argument('-t', '--temperature', type=float, default=1.0)
    parser.add_argument('--topp', type=float, default=0.9)
    parser.add_argument('-s', '--seed', type=int, default=42)
    parser.add_argument('--probe', action='store_true', help='print top-5 logits after prompt')
    args = parser.parse_args()
    if args.steps < 0 or args.seed < 0:
        parser.error('steps and seed must be nonnegative')
    if not math.isfinite(args.temperature):
        parser.error('temperature must be finite')
    if not 0 <= args.topp <= 1:
        parser.error('top-p must be in [0, 1]')
    try:
        if hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8')
        run(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == '__main__':
    main()
