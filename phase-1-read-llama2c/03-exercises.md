# 03 — Exercises

Ten modifications, graded by difficulty. Work in a copy (`cp run.c my_run.c` in a POSIX shell). Keep the final file for inspecting intermediate values during Phase 3.

Rules: predict the effect *before* running, write the prediction in LOG.md, then run and explain any mismatch. A wrong prediction is the most valuable data you can generate.

## Unit 1.3 · Capture a reusable probe

Use E2 to answer one question. **Which input ID and position produced the logits that selected the first generated token?** Predict the row for `Once` and repeat for `One day`. Keep the top five for reading by hand and the entire vector for a numeric comparison in Phase 3. Use E4 to check the cache allocation before working through the other modifications.

Build the [reference C probe](../phase-3-build-numpy/tests/README.md#build-the-c-probe) from the pinned checkout. The build instructions set the input paths. These POSIX commands capture the prompt IDs (including BOS), the full logits, and the first coordinate of layer 0's key and value at each replayed position. The key coordinate is read after RoPE. The values in the TSV come from the C runner's KV cache.

```bash
mkdir -p "$FP32_DUMPS"
probe="$LLAMA2C/fp32_probe"
tokenizer="$LLAMA2C/tokenizer.bin"
"$probe" "$STORIES15M" "$tokenizer" encode 4f6e6365 > "$FP32_DUMPS/once.ids"
"$probe" "$STORIES15M" "$tokenizer" trace "$FP32_DUMPS/once.f32" 1 9038 > "$FP32_DUMPS/once.tsv"
"$probe" "$STORIES15M" "$tokenizer" encode 4f6e6520646179 > "$FP32_DUMPS/one-day.ids"
"$probe" "$STORIES15M" "$tokenizer" trace "$FP32_DUMPS/one-day.f32" 1 3118 2462 > "$FP32_DUMPS/one-day.tsv"
```

The hex arguments are the UTF-8 bytes for `Once` and `One day`. Check the encoded IDs against the replay arguments. `trace` runs `forward` on the supplied IDs in order. Its `argmax_id` column shows what a greedy sample would choose at each position. While the generation loop is still reading the prompt, the next prompt ID takes precedence. On native Windows, use the [Developer PowerShell build](../phase-3-build-numpy/tests/README.md#build-the-c-probe), assign `$probe = "$llama2c/fp32_probe.exe"`, substitute `$model` for `$STORIES15M` and `$dumps` for `$FP32_DUMPS`, and invoke the quoted executable as `& $probe`.

Read back the full logits with NumPy. Pass the path to either `.f32` file as the script's first argument.

```python
import sys

import numpy as np

logits = np.fromfile(sys.argv[1], dtype='<f4').reshape(-1, 32000)
last_row = logits[-1]
for token_id in np.argsort(-last_row, kind='stable')[:5]:
    print(int(token_id), float(last_row[token_id]))
```

Record the checkpoint and tokenizer hashes, runner revision, prompt text, input IDs, and the paths to the TSV and binary file. Each Stories15M row is 128,000 bytes. Compare the last row's leading ID with the first ID returned by `greedy` on the same hex prompt. Which `argmax_id` in the `One day` trace does the CLI ignore at position 0? Which position supplies the first generated token?

Reuse E2's prompt-boundary check and full logits in Phases 3 and 4. Reuse E4's cache-byte calculation when changing model dimensions. The [FP32 verification protocol](../phase-3-build-numpy/tests/README.md#check-b-compare-full-logits-on-fixed-ids) is the full-vector comparison.

## Level 1 — observe and instrument

**E1 — Sampling sweep.** Run `-t 0.0 / 0.5 / 0.8 / 1.0 / 1.5` with `-s 42`, fixed prompt. Save all five outputs. For each, write one sentence on what changed and why (temperature divides logits; Phase 2 doc 03 makes this precise).

**E2 - Logits probe (keep this).** Add an option `-l 1` to `my_run`. Follow the existing option-value parser in `main`. After the last prompt ID has gone through `forward`, print the top five logits before calling `sample`. Include the input ID and position. For example, a trace for `Once` begins with these fields.

```
pos=1 input_id=9038 top5: id=2501 ' upon' ...
```

Put the diagnostic on stderr so the generated text stays readable on stdout. Use `num_prompt_tokens - 1` to identify the position. Rank a copy or keep the leading IDs without changing the logits that `sample` will read. Compare the five IDs with the reference probe's last row, then repeat with the option off to check that the greedy continuation stays the same.

**E3 — Top-k.** Add `-k <k>`: keep the k highest probabilities, renormalize, sample. Test `-k 1` (should equal greedy) and `-k 5 -t 1.5` vs plain `-t 1.5`.

**E4. Cache arithmetic.** Print the byte count after the key and value cache allocations in `malloc_run_state`. In upstream `run.c` the two buffers use `float` elements. Convert to `size_t` before multiplying and print with `%zu`.

```c
	size_t kv_bytes = 2 * (size_t)p->n_layers * p->seq_len * kv_dim * sizeof(*s->key_cache);
	fprintf(stderr, "KV payload: %zu bytes\n", kv_bytes);
```

For Stories15M with six layers, 256 positions, and KV dimension 288, expect 3,538,944 bytes. Print the logits buffer separately. Its 32,000 FP32 values take 128,000 bytes. The classifier's weight reads are a separate part of the forward pass. [Lesson 0004's worked calculation](https://anupam-sing-h.github.io/llm-engine-lab/lessons/0004-the-kv-cache.html#memory)

## Level 2 — controlled damage

Each of these breaks the model in a specific way. The point: *each sub-system's job becomes visible in its absence.*

**E5 — Unroll RoPE.** Replace the rotation with identity (skip the freq_cis application). Prediction first: what happens to story coherence, and why? Run 100 tokens. Explain.

**E6 — Break one residual.** Remove the `x +=` after attention only (keep the FFN one). Prediction, run, explain. Compare damage severity to E5 — what does that tell you about how information flows?

**E7 — Layer ablation.** Zero layer 3's output projection (or simply skip layer 3 entirely). Prediction: catastrophic vs E6's localized damage? Run and see which predictions failed.

**E8 · Change the activation.** Replace the SiLU gate with GELU in your copy. Predict how the logits change. Run the same input through both versions and inspect the first differing logit. Restore SiLU before the parity run.

## Level 3 — real features

**E9 — Tokens/sec meter.** Print generation rate at the end (`generated / wallclock`). Use it to reproduce the Phase 1 timing table with cleaner numbers, and add `-O3 -march=native` to the build; measure the gain (or lack of it — and explain *why* the gain is small for a memory-bound loop).

**E10 — Bigger model, same code.** Run stories110M with your modified `my_run`. Fill the table row. Then answer: with no code changes, what scaled and what stayed fixed? (KV cache ×1, weights ×7.3, RunState scratch barely moved.) This is the bridge to Phase 2 doc 02's cache formulas for real models.

## Exit check

All predictions written down before running, all mismatches explained in LOG.md, `my_run.c` (with `-l`) preserved for Phase 3. When you can do E1–E10 without opening the guided tour, Phase 1 is done.
