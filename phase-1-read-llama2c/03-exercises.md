# 03 — Exercises

Ten modifications, graded by difficulty. Work in a copy: `cp run.c my_run.c`. Keep the final file — Exercise 2's output is the Phase 3 cross-check tool.

Rules: predict the effect *before* running, write the prediction in LOG.md, then run and explain any mismatch. A wrong prediction is the most valuable data you can generate.

## Level 1 — observe and instrument

**E1 — Sampling sweep.** Run `-t 0.0 / 0.5 / 0.8 / 1.0 / 1.5` with `-s 42`, fixed prompt. Save all five outputs. For each, write one sentence on what changed and why (temperature divides logits; Phase 2 doc 03 makes this precise).

**E2 — Logits probe (keep this).** Add a flag `-l` that, right after the prompt is consumed, prints the top-5 logits *before* sampling:

```
top5: id=15496 ' Once' 12.31 | id=300 ' once' 11.02 | ...
```

Notes: printf the token *string* too (you have the tokenizer). This probe is exactly what your NumPy engine must match in Phase 3 — treat it as building lab equipment.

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

**E8 — gelu → silu.** Swap the nonlinearity (`x * sigmoid(x)`). The model was *trained* with gelu, so prediction: slight degradation, not collapse. Run and grade. Lesson: weights and code are a matched pair; "just swapping an activation" in a real engine is a model-compatibility decision, not a style choice.

## Level 3 — real features

**E9 — Tokens/sec meter.** Print generation rate at the end (`generated / wallclock`). Use it to reproduce the Phase 1 timing table with cleaner numbers, and add `-O3 -march=native` to the build; measure the gain (or lack of it — and explain *why* the gain is small for a memory-bound loop).

**E10 — Bigger model, same code.** Run stories110M with your modified `my_run`. Fill the table row. Then answer: with no code changes, what scaled and what stayed fixed? (KV cache ×1, weights ×7.3, RunState scratch barely moved.) This is the bridge to Phase 2 doc 02's cache formulas for real models.

## Exit check

All predictions written down before running, all mismatches explained in LOG.md, `my_run.c` (with `-l`) preserved for Phase 3. When you can do E1–E10 without opening the guided tour, Phase 1 is done.
