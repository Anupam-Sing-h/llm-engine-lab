"""Compare the grouped int8 CLI with the FP32 CLI on a shared token prefix."""

import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from verify_forward import reference, run_replay, write_grouped_checkpoint


BENCHMARK_PROMPT = 'Once'
BENCHMARK_STEPS = 97
MIN_COSINE = 0.995


def run(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True,
                          encoding='utf-8', timeout=120)


def compare_logits(label, fp32, int8, max_error):
    reference.require(np.isfinite(int8).all(), f'{label}: non-finite int8 logits')
    fp32, int8 = fp32.astype(np.float64), int8.astype(np.float64)
    difference = np.abs(fp32 - int8)
    cosine = np.sum(fp32 * int8, axis=1) / (
        np.linalg.norm(fp32, axis=1) * np.linalg.norm(int8, axis=1))
    match = np.count_nonzero(np.argmax(fp32, axis=1) == np.argmax(int8, axis=1))
    print(f'{label}: {fp32.size} logits, max_abs={difference.max():.6f}, '
          f'mean_abs={difference.mean():.6f}, min_cosine={cosine.min():.8f}, '
          f'argmax={match}/{len(fp32)}')
    reference.require(np.all(cosine > MIN_COSINE), f'{label}: cosine below {MIN_COSINE}')
    reference.require(difference.max() <= max_error, f'{label}: max absolute error exceeds {max_error}')


def compare_replay(nano, model, scratch, label, ids, vocab, max_error=0.75):
    fp32 = run_replay([nano, model], scratch / f'{label}-fp32.f32', ids, vocab)
    int8 = run_replay([nano, '--int8', model], scratch / f'{label}-int8.f32', ids, vocab)
    compare_logits(label, fp32, int8, max_error)
    return fp32, int8


def generate(nano, model, tokenizer, prompt, steps):
    command = (nano, '-m', model, '-z', tokenizer, '-p', prompt, '-n', str(steps), '-t', '0')
    ids, text = [], []
    for flags in ((), ('--int8',)):
        result = run(*command, *flags, '--ids')
        reference.require(f'[{steps} forward steps]' in result.stderr,
                          f'{prompt!r}: expected {steps} forward steps')
        ids.append(list(map(int, result.stdout.split())))
        text.append(run(*command, *flags).stdout.strip())
    reference.require(all(ids) and all(text), 'expected generated IDs and decoded text')
    first = next((i for i, (left, right) in enumerate(zip(*ids)) if left != right),
                 min(map(len, ids)))
    print(f'{prompt!r}, {steps} steps: FP32/int8 IDs={len(ids[0])}/{len(ids[1])}, '
          f'first difference={first + 1 if ids[0] != ids[1] else "none"}')
    print(f'  FP32: {text[0]}')
    print(f'  int8: {text[1]}')
    return ids, first


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('nano', 'model', 'tokenizer'):
        parser.add_argument(f'--{name}', required=True, type=lambda path: Path(path).resolve())
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        scratch = Path(directory)
        compare_replay(args.nano, args.model, scratch, 'fixed IDs', reference.FIXED_IDS, 32000)
        ids, first = generate(args.nano, args.model, args.tokenizer, BENCHMARK_PROMPT, BENCHMARK_STEPS)
        reference.require(len(ids[0]) == len(ids[1]) == 96, 'benchmark generated token counts differ')
        encoded = run(args.nano, '-m', args.model, '-z', args.tokenizer,
                      '-p', BENCHMARK_PROMPT, '--encode')
        prompt_ids = list(map(int, encoded.stdout.split()))
        reference.require(prompt_ids == [1, 9038], 'unexpected benchmark prompt IDs')
        fp32, int8 = compare_replay(args.nano, args.model, scratch, 'benchmark FP32 prefix',
                                   prompt_ids + ids[0][:-1], 32000)
        if ids[0] != ids[1]:
            row = len(prompt_ids) - 1 + first
            predictions = []
            for index, logits in enumerate((fp32, int8)):
                ranked = np.argsort(-logits[row], kind='stable')[:2]
                reference.require(ranked[0] == ids[index][first], 'replay did not explain the split')
                gap = logits[row, ranked[0]] - logits[row, ranked[1]]
                predictions.append(f'{ranked[0]} (gap {gap:.6f})')
            print(f'First benchmark split at position {row}: FP32 {predictions[0]}, int8 {predictions[1]}')

        generate(args.nano, args.model, args.tokenizer, 'The little fox waited by the river', 24)
        generate(args.nano, args.model, args.tokenizer, 'At the end of the garden, Mira found a key', 28)

        model = scratch / 'untied.bin'
        write_grouped_checkpoint(model, dim=40, hidden=45)
        compare_replay(args.nano, model, scratch, 'untied grouped KV with full and partial groups',
                       [1, 8, 3, 6, 0, 5, 10], 11, max_error=0.20)
    print('PASS')


if __name__ == '__main__':
    main()
