"""Compare the pinned FP32 runner and NumPy reference on Stories15M."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

REFERENCE = Path(__file__).resolve().parents[1] / 'reference'
sys.path.insert(0, str(REFERENCE))
import nano_engine as nano

FIXED_IDS = [1, 3118, 2462, 29892, 263, 2217, 7826, 4257, 365, 2354, 1476, 263, 15709]
PROMPT = 'One day, a little girl named Lily found a magic'
LOGIT_ATOL = 2e-4


@dataclass(frozen=True)
class LogitComparison:
    cosine: float
    max_abs: float
    left_top: list[int]
    right_top: list[int]

    def passes(self, atol=LOGIT_ATOL):
        return self.cosine > 0.999 and self.max_abs <= atol and self.left_top == self.right_top


def compare_logit_rows(left, right):
    a, b = left.astype(np.float64), right.astype(np.float64)
    cosine = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    max_abs = np.max(np.abs(a - b))
    left_top = np.argsort(-a, kind='stable')[:5].tolist()
    right_top = np.argsort(-b, kind='stable')[:5].tolist()
    return LogitComparison(cosine, max_abs, left_top, right_top)


def replay_numpy(config, weights, ids):
    engine = nano.Engine(config, weights)
    logits = []
    for pos, token in enumerate(ids):
        engine.pos = pos
        logits.append(engine.forward(token))
    return np.stack(logits)


def run(*args):
    return subprocess.run(args, check=True, capture_output=True, encoding='utf-8')


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def compare_logits(config, weights, command, artifacts, atol):
    c_path = artifacts / 'c-logits.f32'
    run(*command, 'replay', c_path, *map(str, FIXED_IDS))
    c_logits = np.fromfile(c_path, dtype='<f4').reshape(len(FIXED_IDS), config['vocab_size'])
    python_logits = replay_numpy(config, weights, FIXED_IDS)
    python_logits.astype('<f4', copy=False).tofile(artifacts / 'numpy-logits.f32')

    require(np.isfinite(c_logits).all() and np.isfinite(python_logits).all(),
            'non-finite logits')
    passed = True
    for pos, (c_row, py_row) in enumerate(zip(c_logits, python_logits)):
        result = compare_logit_rows(c_row, py_row)
        passed &= result.passes(atol)
        print(f'pos={pos:2} id={FIXED_IDS[pos]:5} cosine={result.cosine:.12f} '
              f'max_abs={result.max_abs:.8g} C top5={result.left_top} NumPy top5={result.right_top}')
    print(f'full-logit elementwise limit: {atol:g}')
    require(passed, 'full-logit comparison failed')


def compare_tokenizer(args, config, weights, command):
    vocab, lookup, scores = nano.load_vocab(args.tokenizer, config['vocab_size'])
    tokenizer_args = vocab, lookup, scores
    for prompt in ('', 'Once', PROMPT, '  One day', ' héllo wörld 🧪'):
        c_ids = run(*command, 'encode', prompt.encode('utf-8').hex()).stdout
        c_ids = [int(token) for token in c_ids.split()]
        py_ids = nano.encode(prompt, *tokenizer_args)
        print(f'encode {ascii(prompt)}: C={c_ids} NumPy={py_ids}')
        require(c_ids == py_ids, 'prompt IDs differ')
        if prompt == PROMPT:
            require(py_ids == FIXED_IDS, 'fixed prompt IDs changed')
        if prompt:
            decode = nano.make_decoder(vocab)
            restored = ''.join(decode(a, b) for a, b in zip(py_ids, py_ids[1:]))
            require(restored == prompt, 'NumPy prompt decoding differs')

    for prompt, steps in [('Once', 8), (PROMPT, 32), (PROMPT, 1), ('', 1)]:
        tokens = nano.encode(prompt, *tokenizer_args)
        engine = nano.Engine(config, weights)
        c_ids = run(*command, 'greedy', prompt.encode('utf-8').hex(), str(steps)).stdout
        c_ids = [int(token) for token in c_ids.split()]
        py_ids = [token for _, token, forced in nano.generate(
            engine, tokens, steps, 0, 0.9, np.random.default_rng(42)) if not forced]
        mismatch = next((i for i, (a, b) in enumerate(zip(c_ids, py_ids), 1) if a != b), None)
        if mismatch is None and len(c_ids) != len(py_ids):
            mismatch = min(len(c_ids), len(py_ids)) + 1
        print(f'greedy {ascii(prompt)} steps={steps}: C={c_ids} NumPy={py_ids}; '
              f'first mismatching generated token (1-based)={mismatch}')
        require(mismatch is None, 'greedy IDs differ')
        c, py = run_clis(args, prompt, steps)
        print(f'C CLI stdout:     {c.stdout!r}')
        print(f'NumPy CLI stdout: {py.stdout!r}')
        print(c.stderr.rstrip())
        print(py.stderr.rstrip())

    # Fill every context position with an input ID. Only the last step samples.
    prompt = 'x' + ' x' * (config['seq_len'] - 2)
    ids = nano.encode(prompt, *tokenizer_args)
    require(len(ids) == config['seq_len'], 'boundary prompt did not fill context')
    c, py = run_clis(args, prompt, 0)
    require(f'[{config["seq_len"]} forward steps' in py.stderr, 'context boundary was skipped')
    print(f'context boundary: {len(ids)} input IDs, -n 0; matching CLI output ends '
          f'{c.stdout[-30:]!r}')

    sampled = [
        run(sys.executable, REFERENCE / 'nano_engine.py', '-m', args.model,
            '-z', args.tokenizer, '-p', 'Once', '-n', '16', '-t', '0.8',
            '--topp', '0.9', '-s', '42').stdout
        for _ in range(2)
    ]
    require(sampled[0] == sampled[1], 'NumPy sample with a fixed seed did not repeat')
    print(f'NumPy sampling repeated with seed 42: {sampled[0]!r}')


def run_clis(args, prompt, steps):
    c = run(args.runner, args.model, '-z', args.tokenizer, '-i', prompt, '-n',
            str(steps), '-t', '0')
    py = run(sys.executable, REFERENCE / 'nano_engine.py', '-m', args.model,
             '-z', args.tokenizer, '-p', prompt, '-n', str(steps), '-t', '0', '--probe')
    require(c.stdout == py.stdout, f'CLI output differs at {steps} steps on prompt {prompt[:40]!r}')
    return c, py


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'tokenizer', 'runner', 'probe', 'artifacts'):
        parser.add_argument(f'--{name}', type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument('--atol', type=float, default=LOGIT_ATOL)
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)

    with args.model.open('rb') as f:
        header = struct.unpack('<7i', f.read(28))
    print(f'header (seven signed int32): {header}')
    config, weights = nano.load_checkpoint(args.model)
    print(f'checkpoint bytes={args.model.stat().st_size}, classifier tied='
          f'{weights["wcls"] is weights["emb"]}, '
          f'embedding offset={weights["emb"].offset}, wq shape={weights["wq"].shape}')
    print(f'tokenizer bytes={args.tokenizer.stat().st_size}')
    command = [args.probe, args.model, args.tokenizer]
    compare_logits(config, weights, command, args.artifacts, args.atol)
    compare_tokenizer(args, config, weights, command)
    print('PASS')


if __name__ == '__main__':
    main()
