"""Compare the Phase 4 replay CLI with Phase 3 NumPy and pinned upstream C."""

import argparse
from itertools import cycle, islice
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'phase-3-build-numpy' / 'tests'))
import verify_fp32 as reference


def write_grouped_checkpoint(path, query_key_scale=0.2, *, dim=16, hidden=24):
    layers, heads, kv_heads, vocab, context = 2, 4, 2, 11, 7
    head_size = dim // heads
    kv_dim = kv_heads * head_size
    rng = np.random.default_rng(42)

    def weights(count, scale=0.2):
        return rng.normal(0, scale, count).astype('<f4').tobytes()

    def norm(count):
        return rng.uniform(0.6, 1.3, count).astype('<f4').tobytes()

    rope_table = bytes(4 * context * (head_size // 2))
    path.write_bytes(b''.join((
        struct.pack('<7i', dim, hidden, layers, heads, kv_heads, -vocab, context),
        weights(vocab * dim),
        norm(layers * dim),
        weights(layers * dim * dim, query_key_scale),  # WQ
        weights(layers * kv_dim * dim, query_key_scale),  # WK
        weights(layers * kv_dim * dim),  # WV
        weights(layers * dim * dim),  # WO
        norm(layers * dim),
        weights(layers * hidden * dim),  # W1
        weights(layers * dim * hidden),  # W2
        weights(layers * hidden * dim),  # W3
        norm(dim), rope_table, rope_table, weights(vocab * dim),
    )))


def run_replay(command, path, ids, vocab):
    result = subprocess.run([*command, 'replay', path, *map(str, ids)],
                            capture_output=True, text=True, timeout=180)
    reference.require(result.returncode == 0, f'{command[0]} replay failed: {result.stderr}')
    expected_bytes = 4 * len(ids) * vocab
    reference.require(path.stat().st_size == expected_bytes,
                      f'{command[0]} did not write {len(ids)} complete logit rows')
    return np.fromfile(path, dtype='<f4').reshape(len(ids), vocab)


def compare(label, actual, expected, ids):
    max_abs, min_cosine = 0.0, 1.0
    first = None
    for pos, (left, right) in enumerate(zip(actual, expected)):
        if not (np.isfinite(left).all() and np.isfinite(right).all()):
            first = first or f'position {pos}, token {ids[pos]}: non-finite logits'
            continue
        result = reference.compare_logit_rows(left, right)
        max_abs = max(max_abs, result.max_abs)
        min_cosine = min(min_cosine, result.cosine)
        if first is None and not result.passes():
            index = np.argmax(np.abs(left.astype(np.float64) - right))
            first = (f'position {pos}, token {ids[pos]}, largest-error logit {index}: '
                     f'{left[index]:.9g} vs {right[index]:.9g}, '
                     f'max_abs={result.max_abs:.8g}, cosine={result.cosine:.12f}, '
                     f'top5={result.left_top} vs {result.right_top}, '
                     f'leading gaps={left[result.left_top[0]] - left[result.left_top[1]]:.8g} vs '
                     f'{right[result.right_top[0]] - right[result.right_top[1]]:.8g}')
    print(f'{label}: {actual.size} logits, max_abs={max_abs:.8g}, min_cosine={min_cosine:.12f}, '
          f'first divergence: {first or "none"}')
    return first is None


def compare_case(args, scratch, label, model, ids):
    config, weights = reference.nano.load_checkpoint(model)
    vocab = config['vocab_size']
    port = run_replay([args.nano, model], scratch / f'{label}-nano.f32', ids, vocab)
    upstream = run_replay([args.probe, model, args.tokenizer],
                          scratch / f'{label}-upstream.f32', ids, vocab)
    numpy_logits = reference.replay_numpy(config, weights, ids)
    numpy_pass = compare(f'{label} vs NumPy', port, numpy_logits, ids)
    upstream_pass = compare(f'{label} vs upstream C', port, upstream, ids)
    return numpy_pass and upstream_pass


def verify_rejections(args, scratch, valid_ids):
    path = scratch / 'rejected.f32'

    def reject(ids):
        return subprocess.run([args.nano, args.model, 'replay', path, *map(str, ids)],
                              capture_output=True, text=True, timeout=30)

    result = reject([*valid_ids, reference.FIXED_IDS[0]])
    reference.require(result.returncode != 0 and not path.exists()
                      and 'position 256 is outside the model context' in result.stderr,
                      'position 256 was not rejected before opening the output file')
    print(f'Stories15M position 256 rejected with exit {result.returncode} and no output file')

    for token in ('-1', '32000', '1x', '18446744073709551616'):
        result = reject([*reference.FIXED_IDS, token])
        reference.require(result.returncode != 0 and not path.exists()
                          and f'invalid token ID at position {len(reference.FIXED_IDS)}' in result.stderr,
                          f'invalid token {token} was not rejected before opening the output file')
    print('four invalid replay IDs rejected without creating output')

    path.write_bytes(b'existing output')
    result = reject(reference.FIXED_IDS)
    reference.require(result.returncode != 0 and path.read_bytes() == b'existing output',
                      'replay overwrote an existing file')
    print('existing replay output preserved')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('nano', 'model', 'probe', 'tokenizer'):
        parser.add_argument(f'--{name}', type=lambda path: Path(path).resolve(), required=True)
    args = parser.parse_args()

    print(f'Phase 3 checks: max_abs <= {reference.LOGIT_ATOL:g}, cosine > 0.999, ordered top-five IDs')
    with tempfile.TemporaryDirectory() as directory:
        scratch = Path(directory)
        grouped = scratch / 'grouped.bin'
        large_scores = scratch / 'large-scores.bin'
        grouped_ids = [1, 8, 3, 6, 0, 5, 10]
        write_grouped_checkpoint(grouped)
        write_grouped_checkpoint(large_scores, query_key_scale=8.0)
        fixed = compare_case(args, scratch, 'Stories15M fixed IDs', args.model, reference.FIXED_IDS)
        gqa = compare_case(args, scratch, '4 query heads, 2 KV heads', grouped, grouped_ids)
        stable = compare_case(args, scratch, 'Large attention scores', large_scores, grouped_ids)
        context_ids = list(islice(cycle(reference.FIXED_IDS), 256))
        context = compare_case(args, scratch, 'Stories15M through position 255', args.model, context_ids)
        verify_rejections(args, scratch, context_ids)
    reference.require(fixed and gqa and stable and context, 'full-logit comparison failed')
    print('PASS')


if __name__ == '__main__':
    main()
