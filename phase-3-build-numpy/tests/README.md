# Verify the Stories15M FP32 reference

Run the checks from `phase-3-build-numpy/`. Use the pinned [Phase 0 setup](../../phase-0-foundations/04-environment-setup-windows.md) for the checkpoint and tokenizer. The [verification record](RESULTS.md) lists their SHA-256 digests and the measured results.

## Build the C probe

In a POSIX shell, set the paths below to your upstream checkout and checkpoint. The default paths use the Phase 0 layout. The probe includes the upstream C source with its CLI entry point disabled. It calls the same forward and tokenizer functions as the C runner.

```bash
export LLAMA2C="${LLAMA2C:-$HOME/src/llama2.c}"
export STORIES15M="${STORIES15M:-$HOME/models/stories15M.bin}"
export FP32_DUMPS="${FP32_DUMPS:-$HOME/models/stories15m-fp32}"
cc -O2 -ffp-contract=off -o "$LLAMA2C/run" "$LLAMA2C/run.c" -lm
cc -O2 -ffp-contract=off -I"$LLAMA2C" -o "$LLAMA2C/fp32_probe" tests/fp32_probe.c -lm
```

On native Windows, use a Developer PowerShell and direct the MSVC build products to the upstream checkout.

```powershell
$llama2c = "$HOME/src/llama2.c"
$model = "$HOME/models/stories15M.bin"
$dumps = "$HOME/models/stories15m-fp32"
cl /O2 /fp:precise "/I$llama2c" "/Fo$llama2c/" "/Fe$llama2c/fp32_probe.exe" tests/fp32_probe.c "$llama2c/win.c"
```

The [Phase 1 exercise](../../phase-1-read-llama2c/03-exercises.md#unit-13--capture-a-reusable-probe) uses `trace` to write the same logits as `replay` while printing an input ID, argmax ID, and layer-0 cache coordinates for each position.

## Run the reference checks

Keep one BLAS thread for the comparison. The script runs the full-logit comparison before the tokenizer and generation checks. It saves two little-endian FP32 files to the dump directory. Each file holds 13 rows of 32,000 logits in position order.

```bash
export OPENBLAS_NUM_THREADS=1
python3 -m unittest discover -s tests -v
python3 tests/verify_fp32.py --model "$STORIES15M" --tokenizer "$LLAMA2C/tokenizer.bin" \
  --runner "$LLAMA2C/run" --probe "$LLAMA2C/fp32_probe" --artifacts "$FP32_DUMPS"
```

For native Windows, first build `run.exe` with the Phase 0 MSVC command.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
py -3 -m unittest discover -s tests -v
py -3 tests/verify_fp32.py --model $model --tokenizer "$llama2c/tokenizer.bin" --runner "$llama2c/run.exe" --probe "$llama2c/fp32_probe.exe" --artifacts $dumps
```

To run each generator directly, try the eight-step prompt used by the Phase 1 first run:

```bash
"$LLAMA2C/run" "$STORIES15M" -z "$LLAMA2C/tokenizer.bin" -i "Once" -n 8 -t 0
python3 reference/nano_engine.py -m "$STORIES15M" -z "$LLAMA2C/tokenizer.bin" \
  -p "Once" -n 8 -t 0 --probe
```

Both CLIs print `Once upon a time, there was a`. In C, the prompt flag is `-i` and `-p` sets top-p. In NumPy, `-p` sets the prompt and `--topp` accepts values from 0 to 1. The NumPy `--probe` output shows the scores that select the first generated token.

## Apply the checks to your engine

### Check A. Read the config and weights

Expect `(288, 768, 6, 6, 6, 32000, 256)` from the seven signed integers. The positive `32000` means the classifier shares the embeddings. Check the first embedding row at byte 28 and the file length of 60,816,028 bytes. The offline regression also exercises an untied classifier and a truncated file.

### Check B. Compare full logits on fixed IDs

Feed the IDs directly to `forward`, beginning with a fresh KV cache at position 0. Advance one position per ID. The fixed IDs spell `One day, a little girl named Lily found a magic` after BOS.

```text
1 3118 2462 29892 263 2217 7826 4257 365 2354 1476 263 15709
```

Read the C rows with `np.fromfile(path, dtype='<f4').reshape(13, 32000)`. Compare each row with your engine's logits at the same position. Use cosine above `0.999`, maximum absolute error at most `2e-4`, and matching top-five IDs for this fixture. Different FP32 summation orders and math libraries can change low-order digits. See the [tolerance rationale](RESULTS.md#full-logit-comparison).

### Check C. Compare tokenization and greedy generation

Compare exact prompt IDs including BOS and leading spaces. The Unicode example uses four byte-fallback IDs for the emoji.

| Input, shown as a Python string | Expected IDs |
| --- | --- |
| `'  One day'` | `[1, 259, 3118, 2462]` |
| `' héllo wörld 🧪'` | `[1, 29871, 298, 3610, 417, 281, 1340, 430, 29871, 243, 162, 170, 173]` |

Test greedy generation after the tokenizer matches. Both CLIs count prompt processing toward `-n` and use position `seq_len - 1` when the budget reaches the end of the context. An argmax flip changes the next input. Record the first mismatching generated ID, compare the two highest logits at that position, and check the forward pass on the shared prefix.

NumPy assembles fallback bytes into UTF-8 during decoding. The C CLI filters each single-byte piece through its printability check. Compare exact IDs for Unicode and CLI text for the ASCII prompts. The engines use different random generators, so check seeded stochastic repeatability within each engine.

Reuse the same ID and logit files when you test the Phase 4 C port. Record learner-run results in [LOG.md](../../LOG.md).
