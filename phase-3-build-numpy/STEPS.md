# Phase 3 milestones

Work from `phase-3-build-numpy/`. Use [the parity protocol](tests/README.md) for the fixed inputs, upstream build, and comparison commands. Record your observations in [LOG.md](../LOG.md).

Use `work/engine_stubs.py` as your learner workspace. Update its function signatures and generation loop as you reach the milestones below.

## M0 · Load the checkpoint

Read seven little-endian signed 32-bit integers, followed by the FP32 tensors in [file order](../phase-0-foundations/02-transformer-anatomy.md#6-the-full-tensor-manifest-whats-in-the-checkpoint-file-in-order). The header is 28 bytes. The vocabulary count is positive for tied weights and negative for a separate classifier. Use its magnitude for tensor shapes.

In your learner copy, remove `CHECKPOINT_MAGIC` and update the loader's header and byte-count assumptions to the 28-byte layout.

Print the config and verify that Stories15M uses a tied classifier. The embeddings start at byte 28 and have shape `(32000, 288)`. Q weights have shape `(6, 288, 288)`. FFN gate weights have shape `(6, 768, 288)`. Compare the expected byte count with the file size. Include both legacy RoPE blocks in the count.

## M1 · RMSNorm, SiLU, and softmax

Rename the `gelu` placeholder to `silu`. Use [the math toolkit](../phase-0-foundations/03-math-toolkit.md#2-the-supporting-cast) to implement SiLU, RMSNorm, and softmax.

1. For RMSNorm, predict the output on four ones with four gains of two. Calculate the mean square, add `1e-5` under the square root, and apply the gain. Then compare every output coordinate against the reference at Stories15M's model width of 288.
2. For SiLU, predict the sign of `x / (1 + exp(-x))` at `x = -1, 0, 1`.
3. For softmax, subtract the largest logit before exponentiating. Predict why `[1000, 1001, 1002]` and `[0, 1, 2]` give the same probabilities.

After your attempt, run this in Python from `phase-3-build-numpy/`.

```python
import numpy as np
from reference.nano_engine import rmsnorm as reference_rmsnorm
from work.engine_stubs import rmsnorm, silu, softmax

ones = np.ones(4, dtype=np.float32)
hand_value = 2 / np.sqrt(1 + 1e-5)
np.testing.assert_allclose(rmsnorm(ones, 2 * ones), [hand_value] * 4, rtol=0, atol=1e-6)

x = np.linspace(-3, 4, 288, dtype=np.float32)
gain = np.linspace(0.5, 1.5, 288, dtype=np.float32)
expected = reference_rmsnorm(x, gain)
actual = rmsnorm(x, gain)
np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
print('RMSNorm max absolute error', np.max(np.abs(actual - expected)))

silu_values = silu(np.array([-1, 0, 1], dtype=np.float32))
np.testing.assert_allclose(silu_values, [-0.26894142, 0, 0.73105858], rtol=0, atol=1e-7)

logits = np.array([0, 1, 2], dtype=np.float32)
probabilities = softmax(logits + 1000)
assert np.isfinite(probabilities).all()
np.testing.assert_allclose(probabilities, softmax(logits), rtol=0, atol=1e-7)
np.testing.assert_allclose(probabilities, [0.09003057, 0.24472847, 0.66524096], rtol=0, atol=1e-7)
np.testing.assert_allclose(probabilities.sum(dtype=np.float64), 1, rtol=0, atol=1e-7)
print('M1 checks passed')
```

## M2 · Check one projection

For token ID `1` at position `0`, predict the output shape of `w['wq'][0] @ xb`. `xb` is the token embedding after attention RMSNorm. Each row of the `(288, 288)` weight matrix produces one of the 288 query values. By hand, use rows `[3, 4]` and `[5, 6]` with input `[1, 2]` to check which weights contribute to each output.

In a scratch copy of the [pinned C runner](tests/RESULTS.md#inputs-and-build), insert this immediately after `matmul(s->q, ...)` in `forward`, before RoPE. Nine significant digits preserve each FP32 value when Python reads it back.

```c
if (l == 0 && token == 1 && pos == 0) {
    for (int i = 0; i < dim; ++i) {
        fprintf(stderr, "m2\t%d\t%.9g\t%.9g\n", i, s->xb[i], s->q[i]);
    }
}
```

Save the instrumented source as `my_run.c` beside the pinned upstream `run.c`. Run one step with the same checkpoint and tokenizer, omitting `-i` so the first input is BOS. With the paths from the [parity protocol](tests/README.md#build-the-c-probe), run from `phase-3-build-numpy/`.

```bash
cc -O2 -ffp-contract=off -o "$LLAMA2C/my_run" "$LLAMA2C/my_run.c" -lm
"$LLAMA2C/my_run" "$STORIES15M" -z "$LLAMA2C/tokenizer.bin" -n 1 -t 0 2> m2.tsv
```

For a native Windows build, substitute `my_run.c` and `my_run.exe` for `run.c` and `run.exe` in the [Phase 0 MSVC command](../phase-0-foundations/04-environment-setup-windows.md#native-windows-with-msvc). Set `$llama2c` and `$model` as in the [native probe setup](tests/README.md#build-the-c-probe). In PowerShell, capture stderr as bytes so the TSV keeps the runner's tabs and encoding.

```powershell
$capture = 'from pathlib import Path; from subprocess import run, PIPE; from sys import argv; Path(argv[1]).write_bytes(run(argv[2:], stderr=PIPE, check=True).stderr)'
python -c $capture m2.tsv "$llama2c/my_run.exe" "$model" -z "$llama2c/tokenizer.bin" -n 1 -t 0
```

Save the snippet below as `m2_check.py` in `phase-3-build-numpy/` and run `python m2_check.py <checkpoint-path>` after implementing M0 and the M1 RMSNorm helper.

```python
from pathlib import Path
import sys

import numpy as np
from work.engine_stubs import load_checkpoint, rmsnorm

_, w = load_checkpoint(sys.argv[1])
with Path('m2.tsv').open(encoding='utf-8-sig') as dump:
    rows = (line for line in dump if line.startswith('m2\t'))
    indices, c_xb, c_q = np.loadtxt(
        rows, delimiter='\t', usecols=(1, 2, 3), dtype=np.float32, unpack=True,
    )

xb = rmsnorm(w['emb'][1], w['rms_att'][0])
wq = w['wq'][0]
np.testing.assert_array_equal(indices, np.arange(xb.size))
np.testing.assert_allclose(xb, c_xb, rtol=0, atol=2e-6)
np.testing.assert_allclose(wq @ c_xb, c_q, rtol=0, atol=2e-5)
q = wq @ xb
np.testing.assert_allclose(q, c_q, rtol=0, atol=2e-5)
print('Maximum query error', np.max(np.abs(q - c_q)))
```

Multiplying by the C `xb` first isolates the weight layout and projection. On the Windows FP32 run, the maximum errors were `4.77e-7` for `xb` and `3.81e-6` for `q`. Try `wq.T @ c_xb` and see which assertion catches the change.

## M3 · Add RoPE and cached attention

Replay IDs `[1, 3118]` in order with a fresh cache. For each even coordinate `i` within a head, compute the frequency `1 / 10000**(i / head_size)` and rotate the Q and K pair by `position × frequency`. The pinned C runner skips the stored RoPE blocks. Position 0 is the identity. For position 1, use the first pair of layer-zero Q from the C run, `(-0.33424172, 0.77380848)`, and rotate it by one radian. Check that you get approximately `(-0.83172895, 0.13683580)`.

At each step, write the rotated K and the projected V to the current slot. Each head should read through that slot. Expect head-zero weights `[1.0]` at position 0 and approximately `[0.88984829, 0.11015174]` at position 1. Compare the layer-zero residual after adding the attention output projection and before FFN normalization.

To get the C trace, copy the pinned `run.c` to a scratch directory. In `forward`, insert this before `// ffn rmsnorm`. Build the [existing C probe](tests/README.md#build-the-c-probe) with its include path pointing at the scratch copy of `run.c`. For a native Windows build, copy `win.h` beside the scratch `run.c` and link the pinned `win.c` as usual.

```c
if (l == 0) {
    for (int i = 0; i < dim; ++i) {
        fprintf(stderr, "m3\t%d\t%d\t-1\t%d\t%.9g\n", pos, token, i, x[i]);
    }
    for (int head = 0; head < p->n_heads; ++head) {
        for (int t = 0; t <= pos; ++t) {
            float probability = s->att[head * p->seq_len + t];
            fprintf(stderr, "m3\t%d\t%d\t%d\t%d\t%.9g\n", pos, token, head, t, probability);
        }
    }
}
```

From `phase-3-build-numpy/`, run the instrumented probe. The `replay` subcommand takes the token IDs directly.

```bash
"$LLAMA2C/fp32_probe" "$STORIES15M" "$LLAMA2C/tokenizer.bin" replay m3-logits.f32 1 3118 2> m3.tsv
```

In PowerShell, reuse `$capture` from M2 with the instrumented probe.

```powershell
python -c $capture m3.tsv "$llama2c/fp32_probe.exe" "$model" "$llama2c/tokenizer.bin" replay m3-logits.f32 1 3118
```

In your Python run, save a copy of `(residual, weights)` for each position as `snapshots`. Store the weights as `(6, position + 1)`, one row per query head. Then run this check.

```python
from pathlib import Path
import numpy as np

with Path('m3.tsv').open(encoding='utf-8-sig') as dump:
    rows = np.loadtxt((line for line in dump if line.startswith('m3\t')),
                      delimiter='\t', usecols=(1, 2, 3, 4, 5))

for pos, (token, (residual, weights)) in enumerate(zip((1, 3118), snapshots, strict=True)):
    step = rows[rows[:, 0] == pos]
    np.testing.assert_array_equal(step[:, 1], np.full(len(step), token))
    c_residual = step[step[:, 2] == -1, 4]
    c_weights = step[step[:, 2] >= 0, 4].reshape(6, pos + 1)
    assert np.isfinite(residual).all() and np.isfinite(weights).all()
    np.testing.assert_allclose(weights.sum(axis=1), 1, rtol=0, atol=2e-7)
    np.testing.assert_allclose(weights, c_weights, rtol=0, atol=3e-6)
    np.testing.assert_allclose(residual, c_residual, rtol=0, atol=5e-6)
```

In the Windows CPU run, the largest residual error was `9.32e-8`. Changing the prefix from `:pos+1` to `:pos` at position 1 raised the error to `0.041806`.

For grouped-query attention, use two query heads with queries `[1, 0]` and `[-1, 0]` and one shared KV head. At the two visible positions, use keys `[1, 0]` and `[0, 1]` and values `[2, 0]` and `[0, 4]`. Both queries should use KV head 0. Their probabilities should be about `[0.6697615, 0.3302385]` and `[0.3302385, 0.6697615]`.

## M4 · Compare all logits

Complete the FFN and its residual at every layer. Apply `W2` to `SiLU(W1 @ xb) * (W3 @ xb)`. After the last layer, apply the final RMSNorm and project through the classifier. Stories15M uses the same weights for the classifier and embedding lookup.

Save the checker below as `m4_check.py` in `phase-3-build-numpy/`. With the [C probe and paths set up](tests/README.md#build-the-c-probe), replay the [Check B sequence](tests/README.md#check-b-compare-full-logits-on-fixed-ids) in both engines. Pass the same IDs in the same order and create a fresh cache for each replay.

```bash
ids=(1 3118 2462 29892 263 2217 7826 4257 365 2354 1476 263 15709)
"$LLAMA2C/fp32_probe" "$STORIES15M" "$LLAMA2C/tokenizer.bin" replay m4-logits.f32 "${ids[@]}"
OPENBLAS_NUM_THREADS=1 python3 m4_check.py "$STORIES15M" m4-logits.f32 "${ids[@]}"
```

```python
import sys

import numpy as np
from work.engine_stubs import Engine, load_checkpoint

model, c_path, *raw_ids = sys.argv[1:]
ids = list(map(int, raw_ids))
config, weights = load_checkpoint(model)
engine = Engine(config, weights)
c = np.fromfile(c_path, dtype='<f4').reshape(len(ids), config['vocab_size']).astype(np.float64)
rows = []
for pos, token in enumerate(ids):
    engine.pos = pos
    rows.append(engine.forward(token).copy())
actual = np.stack(rows).astype(np.float64)
assert actual.shape == c.shape
assert np.isfinite(actual).all() and np.isfinite(c).all()

max_error = np.max(np.abs(actual - c), axis=1)
cosine = np.sum(actual * c, axis=1) / (np.linalg.norm(actual, axis=1) * np.linalg.norm(c, axis=1))
c_top = np.argsort(-c, axis=1, kind='stable')[:, :5]
actual_top = np.argsort(-actual, axis=1, kind='stable')[:, :5]
passed = (max_error <= 2e-4) & (cosine > 0.999) & (actual_top == c_top).all(axis=1)
for pos, token in enumerate(ids):
    print(f'{pos=} {token=} max_abs={max_error[pos]:.8g} cosine={cosine[pos]:.12f} top5={actual_top[pos]}')
assert passed.all(), f'First failing position {np.flatnonzero(~passed)[0]}'
```

The Windows CPU replay compared 416,000 logits across 13 positions. The largest error was approximately `5.53e-5`, and the ordered top five matched at every position. Try `[1, 9038]` for a second sequence. If a replay fails, start at the first failing position and compare Q, the rotation, the attention residual, and the FFN in order. Bypassing SiLU produced an error of about `3.97` at position 0 in the scratch run.

## M5 · Match the tokenizer

Read `tokenizer.bin`. The four-byte maximum piece length is 27 in Stories15M, followed by 32,000 scored records. Start with BOS and add one dummy space for a nonempty prompt. Seed tokens from Unicode code points. For an unknown code point, map each UTF-8 byte to ID `byte + 3`. Repeatedly merge the highest-scoring adjacent pair, preferring the leftmost pair on a tie.

Update the learner starter's tokenizer interfaces for the checker and CLI.

- `load_vocab(path, vocab_size)` reads one FP32 score, one signed 32-bit piece length, and that many bytes for each token. Return `(vocab, lookup, scores)`. Index `vocab` and `scores` by token ID, and key `lookup` by piece bytes.
- `encode(text, vocab, lookup, scores)` returns the prompt IDs using the scored merges above.
- `make_decoder(vocab)` returns a stateful `decode(previous, token)` function.

When decoding, remove one dummy space after BOS. Decode `<0xHH>` pieces as bytes and assemble UTF-8 across token boundaries. Predict the IDs for the bytes `F0 9F A7 AA` in `🧪` and which token can first emit the complete character.

Save this as `m5_check.py` in `phase-3-build-numpy/` after implementing the tokenizer helpers. Run it with Python and pass the [built probe](tests/README.md#build-the-c-probe), the Stories15M checkpoint, and its tokenizer as the three arguments, in that order. Passing prompts as hex preserves their UTF-8 bytes across shells.

```python
import subprocess
import sys

from work.engine_stubs import encode, load_vocab, make_decoder

probe, checkpoint, tokenizer = sys.argv[1:]
vocab, lookup, scores = load_vocab(tokenizer, 32000)
prompts = (
    '', 'Once', 'One day, a little girl named Lily found a magic',
    '  One day', ' héllo wörld 🧪', ' \tCafe\u0301 🚀🧪  ',
)
for prompt in prompts:
    raw = prompt.encode('utf-8')
    run = subprocess.run(
        [probe, checkpoint, tokenizer, 'encode', raw.hex()],
        check=True, capture_output=True,
    )
    c_ids = list(map(int, run.stdout.split()))
    ids = encode(prompt, vocab, lookup, scores)
    assert ids == c_ids, (repr(prompt), ids, c_ids)
    decode = make_decoder(vocab)
    text = ''.join(decode(previous, token) for previous, token in zip(ids, ids[1:]))
    assert text.encode('utf-8') == raw, (repr(prompt), repr(text))
    print(ascii(prompt), ids)
```

The six prompts matched the pinned C tokenizer. The empty prompt returned only `[1]`, the two-space prompt returned `[1, 259, 3118, 2462]`, and the emoji finished after fallback IDs `[243, 162, 170, 173]`. In a toy vocabulary with equal scores for `ab` and `bc`, check that `abc` merges as `ab` followed by `c`. Either tie-break can decode back to the same text, so compare IDs.

## M6 · Generate and sample

Count a total of `-n` forward steps, including prompt processing. The last prompt ID's logits select the first generated ID. A budget of zero selects the full context, and selecting BOS ends the loop. For positive temperature, apply softmax after scaling the logits. With top-p sampling, keep the entry that first takes cumulative probability strictly above the threshold.

In `run`, unpack `vocab, lookup, scores = load_vocab(args.vocab, C['vocab_size'])` and call `encode(args.prompt, vocab, lookup, scores)`. Set `total = C['seq_len'] if args.steps == 0 else min(args.steps, C['seq_len'])`. Iterate with `for pos in range(total)` and set `engine.pos = pos` before `forward`. Remove the early context break so the last valid position can select an ID. If you use `--probe`, print those logits at `pos == n_forced`.

Keep `n_forced = len(tokens) - 1`. At `pos < n_forced`, select `tokens[pos + 1]`. At later positions, use the sampler. Stop if `nxt == BOS`. Call `decode(token, nxt)` before assigning `token = nxt`, so the decoder receives the previous ID. Pass the path to `tokenizer.bin` with `-z` when running the starter.

In a scratch copy of your engine, add the following between selection of `nxt` and the BOS stop check. A selected BOS appears in the trace and ends the request before it reaches the text output.

```python
if pos >= n_forced:
    print(f'm6\t{pos}\t{nxt}', file=sys.stderr)
```

Run the [C probe](tests/README.md#build-the-c-probe) in `greedy` mode with prompt hex `4f6e6365` and step budget `8`. Run your scratch engine with `-p Once -n 8 -t 0` and compare the selected IDs. Expect `[2501, 263, 931, 29892, 727, 471, 263]`, starting at position 1.

Use the 13-ID prompt from [Check B](tests/README.md#check-b-compare-full-logits-on-fixed-ids) at budgets 1 and 32. Expect zero and 20 selected IDs, respectively. To check the context limit, use `'x' + ' x' * 254` and `-n 0`. The pinned tokenizer yields 256 prompt IDs including BOS, and the sole selection is ID 29899 at position 255.

Repeat `-p Once -n 16 -t 0.8 --topp 0.9 -s 42` twice and compare the selected IDs and text within your engine. The scratch run generated the same 15 IDs both times, yielding `Once upon a time, there was a little girl named Lily. She loved`. RNGs and sampling order can differ across implementations. For a boundary check, use four equal logits with `top_p=0.5`. The running sum equals 0.5 after the second entry and first exceeds it after the third.

## M7 · Measure

Use the short and long prompts from the [Unit 2.4 lab](../labs/0005-prefill-decode/README.md). Count encoded prompt IDs including BOS and keep eight generated IDs for both cases. Start the clock before the first forward pass, mark the first generated ID as soon as it is selected, and stop at selection of the eighth. These boundaries measure prefill plus first-ID selection, followed by seven decode steps.

The following timing loop takes an initialized FP32 `engine` and the two encoded prompts in `prompts`. Reuse the loaded weights and begin each request at position zero. The cache prefix is recomputed on every request. Run one warm-up per prompt and seven measured requests each, alternating their order.

```python
from time import perf_counter_ns
import numpy as np

def time_request(ids):
    selected = []
    token = ids[0]
    start = perf_counter_ns()
    for pos in range(len(ids) + 7):
        engine.pos = pos
        logits = engine.forward(token)
        if pos + 1 < len(ids):
            token = ids[pos + 1]
        else:
            token = int(np.argmax(logits))
            if not selected:
                first_ready = perf_counter_ns()
            assert token != 1
            selected.append(token)
    end = perf_counter_ns()
    assert len(selected) == 8
    return (first_ready - start) / 1e6, (end - first_ready) / 1e6, selected

warm = [time_request(ids)[2] for ids in prompts]
samples = [[], []]
for repeat in range(7):
    for index in ((0, 1) if repeat % 2 == 0 else (1, 0)):
        prefill_ms, decode_ms, ids = time_request(prompts[index])
        assert ids == warm[index]
        samples[index].append((prefill_ms, decode_ms))

for ids, rows in zip(prompts, samples, strict=True):
    timings = np.array(rows)
    print(len(ids), 'prompt IDs, 8 generated', 'median, min, max in ms',
          np.median(timings, axis=0), timings.min(axis=0), timings.max(axis=0))
```

Windows CPU, FP32 Stories15M, Python 3.12.7, NumPy 1.26.4, one BLAS thread. The measured interval begins after loading and tokenizing, and ends before text decoding. Values are the median and observed range from seven warm runs per prompt.

| Prompt IDs | Generated IDs | Prefill + first ID (ms) | Later 7 decode steps (ms) |
| ---: | ---: | ---: | ---: |
| 2 | 8 | 21.50 (19.46–32.67) | 81.34 (67.92–97.49) |
| 37 | 8 | 441.43 (389.73–565.15) | 79.83 (72.09–88.53) |

The longer prompt took about 20.5× as long to reach the first generated ID. The ranges for later decode overlapped. For a diagnostic run, bypassing SiLU first changed the layer-zero FFN gate at position 0. The resulting logit vector had cosine similarity `0.99513887` and maximum absolute error `3.96664` against the correct scratch run. Both selected ID 9038, but the gap between the top two logits shrank from about `1.757` to `1.191`.

For the Phase 3 exit check, replay a different prompt and explain the first generated ID using the C logits at the last prompt position. On `One morning, a rabbit found a red kite`, both engines selected ID 29889 (`.`) first. The C score led ID 297 by approximately `0.69557`, and all eight greedy IDs matched.

Carry the fixed-ID parity checks and timing boundaries into [Phase 4](../phase-4-port-to-c/README.md), starting with the C checkpoint loader.
