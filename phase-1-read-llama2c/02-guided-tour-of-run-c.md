# 02 — Guided tour of `run.c`

The centerpiece of Phase 1. Read this doc with the file open. Function names and behavior are stable; exact line numbers drift with the repo, so every section below tells you *what to find*, not where.

## 0. Reading order

Resist reading top to bottom. Read in dependency order — every function is readable in terms of the ones above it:

```
1. structs      (the data model: Config, TransformerWeights, RunState, Tokenizer, Sampler)
2. main         (the CLI: how the pieces get wired)
3. generate     (the loop you already know from Phase 0)
4. forward     (the transformer — read last, it's the only hard part)
5. helpers      (rmsnorm, softmax, matmul)
6. tokenizer    (init, decode, encode)
7. sample       (temperature + top-p)
```

The rest of this doc walks those seven stops with the questions you must answer at each.

---

## 1. The structs — the data model

Five small structs hold the entire engine's state. Before anything else, write down what each is *for* in one line:

- **Config** — the seven numbers that describe the model: `dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len`. Every malloc in the file is derived from these. This is what a "7B model config" is — seven integers.
- **TransformerWeights** holds pointers into the mapped FP32 checkpoint. Find how the sign of `vocab_size` tells `read_checkpoint` whether `wcls` reuses the embedding table. Follow the offsets in `memory_map_weights` against the Phase 0 tensor manifest.
- **RunState** — the *scratch space*: every intermediate vector the forward pass needs (`x`, `xb`, `hb`, `q`, `k`, `v`, attention scores, `logits`), plus the **KV cache**. Question to answer: why is all of this `calloc`'d once at startup instead of allocated per token? (Answer in terms of both speed and what would happen at `seq_len` boundary.)
- **Tokenizer** — the vocab strings, their scores, a sorted copy for lookup, and `max_token_length`.
- **Sampler** — `temperature`, `topp`, the RNG state, and a `probindex` scratch array for top-p. Note how little state sampling needs: two floats and a dice roll.

**Checkpoint quiz 1.** Compute the KV allocation for Stories15M. The cache holds `n_layers × 2 × seq_len × kv_dim` floats. With `kv_dim = 288`, the payload is `6 × 2 × 256 × 288 × 4 = 3,538,944 bytes`, or 3.375 MiB. Compute it again for a model with 32 layers, 32 query heads, eight KV heads, head size 128, 4,096 positions, and FP32. The payload is 1 GiB. [Lesson 0004's calculator](https://anupam-sing-h.github.io/llm-engine-lab/lessons/0004-the-kv-cache.html#memory) can check both results.

## 2. `main` — the wiring

Answer these while reading:

- Which seven integers go into `Config`? Find where the FP32 weight data begins.
- Which object opens the checkpoint? Which object owns the scratch buffers?
- Trace the positional checkpoint argument and the `-i` prompt text from `main` to where each gets used.

## 3. `matmul` in the FP32 engine

`matmul` reads a row of weights per output coordinate. If the input has `n` elements and the output has `d`, row `i` starts at `w + i * n` and gives one of the `d` dot products. Each dot product accumulates in a `float`. [Upstream FP32 matmul](https://github.com/karpathy/llama2.c/blob/master/run.c#L202-L214)

For the optional int8 comparison, open `runq.c` with a matching quantized checkpoint. Its loader maps stored int8 weights and scales. Before a quantized multiplication, `quantize` finds the largest absolute activation in each group and scales by that value divided by 127. The multiply accumulates integer products within each group and applies the input and weight scales. The cache arrays still hold floats. [Upstream quantized engine](https://github.com/karpathy/llama2.c/blob/master/runq.c)

**Checkpoint quiz 2:**
1. How many FP32 weights does one 288-number output projection read per row?
2. In `runq.c`, why use a scale per group of 32 values? What happens to a group's resolution when one value is an outlier?
3. Which bytes stay the same in a KV allocation if you change only the weight format?

## 4. `forward` — the transformer, one token at a time

Trace `forward` for one token at position `pos` and write the shape of every array next to each operation. The [attention walkthrough](https://anupam-sing-h.github.io/llm-engine-lab/lessons/foundations-one-attention-head.html) works through the projections, scores, and output for a single head first.

```
x ← embedding row for token                      (288)
per layer l:
  rmsnorm(x) → xb
  q = wq[l]·xb                                 (288)
  kcache[l][pos] = wk[l]·xb                    (kv_dim)
  vcache[l][pos] = wv[l]·xb                    (kv_dim)
  RoPE: rotate q and the just-written key in place
  per head h:
    scores[t] = dot(q_h, kcache[l][t]_h)/√head_size   for t = 0..pos
    softmax(scores) ; out_h = Σ scores[t]·vcache[l][t]_h
  x ← x + wo[l]·(all heads concatenated)
  rmsnorm(x) → xb
  h = silu(w1[l]·xb) ⊙ (w3[l]·xb) ;  x ← x + w2[l]·h
final rmsnorm ; logits = wcls·x
```

The details worth hunting down (each is a bullet in your margin notes):

1. **The GQA mapping.** Find the line that maps Q-head `h` to its KV-head. With 6=6 it's the identity; make sure you can say what it would do with 32 Q heads and 8 KV heads.
2. **RoPE at runtime.** Find how `head_dim`, the position, and the base 10,000 set the angle. Trace `cosf` and `sinf` into one pair of coordinates.
3. **The KV cache indices.** Where does `pos` enter the score loop? Note that attention at position `pos` sees caches `[0..pos]` — never the future. (The loop bound *is* the causal mask. There is no mask matrix anywhere; find where it got replaced by the loop range.)
4. **Residual adds.** Two per layer: after attention's output projection, after FFN's down-projection. Miss one in your head and you've built a broken model — this is the #1 porting bug in Phase 3.
5. **SwiGLU.** Find the SiLU calculation in the feed-forward block. Which projection does it act on before the elementwise product?
6. **The final `logits` buffer.** Its size and which matmul writes it. Note `forward`'s return — who turns logits into probabilities, and when (inside `sample`, not `forward`).

**Checkpoint quiz 3:** with the file closed, write the forward pass in pseudocode including all buffer names (`x`, `xb`, `hb`, `kcache`, ...) from memory. Compare. Anything missing goes in LOG.md as "shaky."

## 5. The tokenizer and its merges

Three functions:

- **`build_tokenizer`** reads the maximum token length, then a score, byte length, and byte string for each entry.
- **`decode`** looks up a piece for an ID and resolves raw byte tokens. `safe_printf` filters single-byte output before printing it.
- **`encode`** looks up UTF-8 pieces and falls back to individual byte IDs. It repeatedly chooses the highest-scoring merge among adjacent candidates. Follow `vocab_scores` and `str_lookup` through one iteration. [Upstream tokenizer](https://github.com/karpathy/llama2.c/blob/master/run.c#L338-L526)

**Checkpoint quiz 4:** what does the model see when you type "hello world" vs "Hello world"? What do BOS (id 1) and EOS (id 2) decode to, and where does the generate loop stop?

## 6. `sample` — two floats and a dice

Read `sample(logits, ...)`:

1. Temperature: divide logits by `temperature` (or argmax when 0).
2. Softmax → probabilities.
3. Top-p: sort probabilities descending (into that `probindex` scratch), accumulate until the running sum **crosses** `topp`, keep everything up to and including the crossing entry, renormalize, roll the RNG against the cumulative distribution.

**Checkpoint quiz 5:**
1. Why is the *crossing* entry kept rather than dropped? (Think about what happens with a very peaked distribution and `topp = 0.9`.)
2. Where does the seed enter, and why does the same seed + same prompt reproduce exactly?
3. Top-k is *not* implemented. Sketch how you'd add it (you will, in Exercise 3).

## 7. `generate` — the loop you already know

`generate` calls `forward` for each input token. While it consumes the prompt, it takes the next prompt token. At the last prompt position and after it, it samples the next token from the logits. It prints that token's text piece and uses its ID for the next iteration. Find the step limit and the separate condition that checks token ID 1. [Upstream generation loop](https://github.com/karpathy/llama2.c/blob/master/run.c#L671-L719)

---

## When you're done

You have now read a complete engine: loader, tokenizer, transformer, sampler, loop. Two things remain: the exercises (doc 03) — which turn reading into ownership — and the honest admission of what this engine *lacks* compared to llama.cpp: no multi-threading, no GEMM prefill, no GGUF or int4, no batching, no offload. That admission is the Phase 2 syllabus.
