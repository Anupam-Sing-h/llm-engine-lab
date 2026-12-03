"""Check the Phase 4 tokenizer and generation CLI against the FP32 references."""

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'phase-3-build-numpy' / 'tests'))
import verify_fp32 as reference


def run(*args, **kwargs):
    return subprocess.run(args, capture_output=True, encoding='utf-8', timeout=90, **kwargs)


def output(*args):
    result = run(*args)
    reference.require(result.returncode == 0, f'{args[0]} exited {result.returncode}: {result.stderr}')
    return result.stdout


def ids(text):
    return list(map(int, text.split()))


def compare_ids(label, actual, expected):
    if actual != expected:
        start = next((i for i, pair in enumerate(zip(actual, expected)) if pair[0] != pair[1]),
                     min(len(actual), len(expected)))
        raise SystemExit(f'{label} first mismatch at index {start}: '
                         f'C={actual[start:start + 1]} reference={expected[start:start + 1]}')


def check_prompts(cli, probe, tokenizer):
    prompts = ('', '  One day', '\tA  B\n', ' h\xe9llo w\xf6rld \U0001f9ea',
               '\u0928\u092e\u0938\u094d\u0924\u0947\U0001f319', reference.PROMPT)
    for prompt in prompts:
        expected = reference.nano.encode(prompt, *tokenizer)
        actual = ids(output(*cli, '--prompt', prompt, '--encode'))
        compare_ids(f'encode {ascii(prompt)} vs NumPy', actual, expected)
        if probe:
            upstream = ids(output(*probe, 'encode', prompt.encode('utf-8').hex()))
            compare_ids(f'encode {ascii(prompt)} vs upstream', actual, upstream)
        print(f'encode {ascii(prompt)}: {actual}')

    actual = ids(output(*cli, '--prompt=--probe', '--encode'))
    compare_ids('encode an explicit switch-like prompt', actual, reference.nano.encode('--probe', *tokenizer))
    prompt = prompts[3]
    steps = len(reference.nano.encode(prompt, *tokenizer)) - 1
    text = output(*cli, '-p', prompt, '-n', str(steps), '-t', '0')
    reference.require(text == prompt + '\n', f'UTF-8 fallback round trip differed: {ascii(text)}')
    print('Unicode prompt round-tripped through normal CLI output')


def check_greedy(cli, probe, config, weights, tokenizer):
    cases = (('', 1), ('Once', 8), (reference.PROMPT, 32), (reference.PROMPT, 1),
             ('The little fox waited by the river', 24),
             ('At the end of the garden, Mira found a key', 28))
    for prompt, steps in cases:
        tokens = reference.nano.encode(prompt, *tokenizer)
        engine = reference.nano.Engine(config, weights)
        reference_steps = list(reference.nano.generate(engine, tokens, steps, 0, 0.9,
                                                        np.random.default_rng(42)))
        expected = [token for _, token, forced in reference_steps if not forced]
        args = [*cli, '-p', prompt, '-n', str(steps), '-t', '0']
        actual = ids(output(*args, '--ids'))
        compare_ids(f'greedy {ascii(prompt)} vs NumPy', actual, expected)
        if probe:
            upstream = ids(output(*probe, 'greedy', prompt.encode('utf-8').hex(), str(steps)))
            compare_ids(f'greedy {ascii(prompt)} vs upstream', actual, upstream)
        decode = reference.nano.make_decoder(tokenizer[0])
        expected_text = ''.join(decode(previous, token) for previous, token, _ in reference_steps
                                if token != reference.nano.BOS)
        reference.require(output(*args) == expected_text + '\n', f'greedy text differs for {ascii(prompt)}')
        print(f'greedy {ascii(prompt)} steps={steps}: {actual}')


def check_cli_probe(cli, config, weights, tokenizer):
    prompt = 'Once'
    tokens = reference.nano.encode(prompt, *tokenizer)
    logits = reference.replay_numpy(config, weights, tokens)[-1]
    expected = np.argsort(-logits, kind='stable')[:5].tolist()
    result = run(*cli, '--prompt=Once', '-n=8', '--temperature=0', '--probe')
    reference.require(result.returncode == 0 and result.stdout == 'Once upon a time, there was a\n',
                      f'normal CLI output differs: {result}')
    actual = [int(token) for token in re.findall(r'^  id=(\d+) ', result.stderr, flags=re.MULTILINE)]
    compare_ids('probe top five', actual, expected)
    reference.require('[8 forward steps]' in result.stderr, 'probe run did not perform 8 steps')
    print(f'normal CLI output: {result.stdout.strip()} | probe IDs: {actual}')

    # The forward step budget includes input IDs and can consume the entire context.
    prompt = 'x' + ' x' * (config['seq_len'] - 2)
    reference.require(len(reference.nano.encode(prompt, *tokenizer)) == config['seq_len'],
                      'boundary prompt did not fill the model context')
    result = run(*cli, '-p', prompt, '-n', '0', '-t', '0', '--ids')
    reference.require(result.returncode == 0 and len(ids(result.stdout)) == 1
                      and f'[{config["seq_len"]} forward steps]' in result.stderr,
                      'generation did not stop at the end of the model context')
    print(f'--steps 0 consumed the {config["seq_len"]}-step context and sampled once')


def check_sampling(cli):
    command = (*cli, '-p', 'Once', '-n', '24', '-t', '0.8')

    def sample(seed, topp):
        return ids(output(*command, '--seed', str(seed), '--topp', str(topp), '--ids'))

    first = sample(42, 0.65)
    reference.require(bool(first), 'seeded sampling emitted no IDs')
    compare_ids('second seed-42 run', sample(42, 0.65), first)
    reference.require(sample(43, 0.65) != first, 'changing the seed did not change the sampled sequence')
    full = sample(42, 0)
    compare_ids('top-p 1 vs top-p 0', sample(42, 1), full)
    reference.require(full != first, 'changing top-p did not change the sampled sequence')
    text_command = (*command, '--topp', '0.65', '-s', '42')
    reference.require(output(*text_command) == output(*text_command), 'seeded CLI text did not repeat')
    print(f'seed 42, temperature 0.8, top-p 0.65 repeated {len(first)} generated IDs: {first}')
    print('different seed and top-p changed the sample; top-p 0 and 1 selected the same sequence')


def check_invalid_inputs(cli, nano, model, vocab):
    for flags in (('-n', '-1'), ('-s', '-1'), ('-t', 'nan'), ('--topp', '1.1'), ('-p', '--probe')):
        result = run(*cli, *flags)
        reference.require(result.returncode != 0 and not result.stdout, f'invalid options accepted: {flags}')
    data = vocab.read_bytes()
    with tempfile.TemporaryDirectory() as root:
        malformed = Path(root) / 'tokenizer.bin'
        for content, reason in ((data[:-1], 'truncated tokenizer'), (data + b'\0', 'more entries')):
            malformed.write_bytes(content)
            result = run(nano, '--model', model, '--vocab', malformed, '--encode')
            reference.require(result.returncode != 0 and not result.stdout and reason in result.stderr,
                              f'invalid tokenizer accepted: {reason}')
    print('invalid generation flags and malformed tokenizers rejected')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('nano', 'model', 'tokenizer', 'upstream-probe'):
        parser.add_argument(f'--{name}', type=lambda path: Path(path).resolve(), required=name != 'upstream-probe')
    args = parser.parse_args()
    cli = [args.nano, '-m', args.model, '-z', args.tokenizer]
    probe = [args.upstream_probe, args.model, args.tokenizer] if args.upstream_probe else None
    config, weights = reference.nano.load_checkpoint(args.model)
    tokenizer = reference.nano.load_vocab(args.tokenizer, config['vocab_size'])

    print('Comparing with NumPy and pinned upstream C' if probe else 'Comparing with NumPy')
    check_prompts(cli, probe, tokenizer)
    check_greedy(cli, probe, config, weights, tokenizer)
    check_cli_probe(cli, config, weights, tokenizer)
    check_sampling(cli)
    check_invalid_inputs(cli, args.nano, args.model, args.tokenizer)
    print('PASS')


if __name__ == '__main__':
    main()
