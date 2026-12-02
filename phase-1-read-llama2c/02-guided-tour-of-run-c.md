# 02 — Guided tour of `run.c`

The centerpiece of Phase 1. Read this doc with the file open. Function names and behavior are stable; exact line numbers drift with the repo, so every section below tells you *what to find*, not where.

## 0. Reading order

Resist reading top to bottom. Read in dependency order — every function is readable in terms of the ones above it:

```
1. structs      (the data model: Config, TransformerWeights, RunState, Tokenizer, Sampler)
2. main         (the CLI: how the pieces get wired)
3. generate     (the loop you already know from Phase 0)
4. forward     (the transformer — read last, it's the only hard part)
5. helpers      (rmsnorm, softmax, matmul, quantize, gelu)
6. tokenizer    (init, decode, encode)
7. sample       (temperature + top-p)
```

The rest of this doc walks those seven stops with the questions you must answer at each.

---

## 1. The structs — the data model

Five small structs hold the entire engine's state. Before anything else, write down what each is *for* in one line:

- **Config** — the seven numbers that describe the model: `dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len`. Every malloc in the file is derived from these. This is what a "7B model config" is — seven integers.
- **TransformerWeights** — pointers into one big float array: the 14-tensor manifest from Phase 0 doc 02 §6, exactly. Each pointer is computed as an offset from the last one. Find the magic number `20240326` — the file-format sanity check — and the `shared_weights` logic: if reading one more classifier-sized block *fails*, the classifier is tied to the embedding table and `wcls` points at `token_embedding_table`.
- **RunState** — the *scratch space*: every intermediate vector the forward pass needs (`x`, `xb`, `hb`, `q`, `k`, `v`, attention scores, `logits`), plus the **KV cache**. Question to answer: why is all of this `calloc`'d once at startup instead of allocated per token? (Answer in terms of both speed and what would happen at `seq_len` boundary.)
- **Tokenizer** — the vocab strings, their scores, a sorted copy for lookup, and `max_token_length`.
- **Sampler** — `temperature`, `topp`, the RNG state, and a `probindex` scratch array for top-p. Note how little state sampling needs: two floats and a dice roll.

**Checkpoint quiz 1.** Compute the KV allocation for Stories15M. The cache holds `n_layers × 2 × seq_len × kv_dim` floats. With `kv_dim = 288`, the payload is `6 × 2 × 256 × 288 × 4 = 3,538,944 bytes`, or 3.375 MiB. Compute it again for a model with 32 layers, 32 query heads, eight KV heads, head size 128, 4,096 positions, and FP32. The payload is 1 GiB. [Lesson 0004's calculator](../lessons/0004-the-kv-cache.html#memory) can check both results.

## 2. `main` — the wiring

Answer these while reading:

- Which weights does the model file's *header* come from, and in what order? (Seven ints, then floats forever.)
- After `checkpoint_init`, find the **quantize** calls: which tensors get converted to int8, and which are left in fp32? (Matmul weights quantized; embeddings, norms, and the RoPE tables not.) Why do you think the embedding table — over half this model — is left alone? (Hint: it's indexed, not multiplied; there is no dot product to accelerate. The classifier *does* get a matmul — check whether `run.c` quantizes `wcls` or pays fp32 there, and compare with your Phase 1 timing theory.)
- The `-i` interactive flag and the CLI: how does a positional prompt argument flow into `generate`?

## 3. `quantize` + quantized `matmul` — the first real trick

Read these two functions as a pair; they are the engine's one performance idea.

**`quantize(x, q, n)`** — walks the weight rows in groups of `GS = 32` floats. For each group: subtract the group mean, find the max absolute value, scale so it fits in int8 (`scale = absmax/127` or similar — verify the exact convention), round each float to `int8`, store one `float` scale per group.

**`matmul` (quantized version)** — a dot product where one side is int8. Read closely: the products are accumulated in an **integer** variable, and the scale is applied *once per group* at the end. Integer multiply-adds are cheaper than float, but the real win is bytes: 32 floats → 32 bytes + 4 scale bytes ≈ 4× less memory traffic than fp32.

**Checkpoint quiz 2:**
1. Why group at 32 instead of one scale for the whole row? (Try to answer before looking at Phase 2 doc 04 — it's the range/outlier story.)
2. What is lost when mean-subtraction and per-group scaling are skipped? (You'll implement the naive version in Phase 4 and compare.)
3. Where does the KV cache *not* get quantized here — and what would break if you quantized it carelessly? (Phase 2 doc 02 §"KV quantization" completes this thought.)

## 4. `forward` — the transformer, one token at a time

The heart. Read it with the Phase 0 doc 02 diagram beside you; it follows the diagram *exactly*. Trace it once end-to-end for one token at position `pos`, and write the shape of every array next to every line:

```
x ← embedding row for token                      (288)
per layer l:
  rmsnorm(x) → xb
  q = wq[l]·xb ; k = wk[l]·xb ; v = wv[l]·xb     (q: 288, k/v: kv_dim)
  RoPE: rotate q and k using freq_cis_real/imag[pos]   ← PRECOMPUTED tables
  kcache[l][pos] ← k ; vcache[l][pos] ← v        ← the KV cache write
  per head h:
    scores[t] = dot(q_h, kcache[l][t]_h)/√head_size   for t = 0..pos
    softmax(scores) ; out_h = Σ scores[t]·vcache[l][t]_h
  x ← x + wo[l]·(all heads concatenated)
  rmsnorm(x) → xb
  h = gelu(w1[l]·xb) ⊙ (w3[l]·xb) ;  x ← x + w2[l]·h
final rmsnorm ; logits = wcls·x
```

The details worth hunting down (each is a bullet in your margin notes):

1. **The GQA mapping.** Find the line that maps Q-head `h` to its KV-head. With 6=6 it's the identity; make sure you can say what it would do with 32 Q heads and 8 KV heads.
2. **RoPE from tables.** The rotation is a 2×2 matrix multiply using `freq_cis_real/imag[pos]` — confirm the (even, odd) pairing in the loop. Why are the tables sized (seq_len, head_size/2)?
3. **The KV cache indices.** Where does `pos` enter the score loop? Note that attention at position `pos` sees caches `[0..pos]` — never the future. (The loop bound *is* the causal mask. There is no mask matrix anywhere; find where it got replaced by the loop range.)
4. **Residual adds.** Two per layer: after attention's output projection, after FFN's down-projection. Miss one in your head and you've built a broken model — this is the #1 porting bug in Phase 3.
5. **gelu, not silu** — the tinyllamas' nonlinearity. Find the tanh approximation constant `0.044715`.
6. **The final `logits` buffer.** Its size and which matmul writes it. Note `forward`'s return — who turns logits into probabilities, and when (inside `sample`, not `forward`).

**Checkpoint quiz 3:** with the file closed, write the forward pass in pseudocode including all buffer names (`x`, `xb`, `hb`, `kcache`, ...) from memory. Compare. Anything missing goes in LOG.md as "shaky."

## 5. The tokenizer — honest about being "fake BPE"

Three functions:

- **`tokenizer_init`** — reads the 256-byte header, then per token: a `float` score, a 4-byte length, the string bytes. 32,000 entries. Find where `max_token_length` is computed and why the encode loop needs it.
- **`decode`** — token id → string, with one subtlety to *find*: a **pending buffer**. Some tokens are fragments of multi-byte UTF-8 characters, so the engine can't print immediately; it holds bytes back until the next token proves they're complete. Find the code that does this — it's the most-copied-without-understanding tokenizer trick in the ecosystem.
- **`encode`** — greedy longest-match: at each position, try the longest candidate string (bounded by `max_token_length`) via `str_lookup` (binary search over a pre-sorted copy of the vocab), emit its id, advance; on no match, skip a byte. Karpathy calls it "fake BPE" in the comments. Real BPE builds merges *during training* and encodes by applying merge rules; this approximates the result. Consequences (explore them): SentencePiece models tokenize a leading space into the next word's token; casing matters; unknown bytes get skipped.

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

One page that should hold no surprises after Phase 0 doc 01 §3: feed BOS, feed prompt tokens (each gets a `forward` — this is "prefill," reusing the KV cache the same way decode does), then loop: forward → sample → print piece → stop on EOS or `pos == seq_len`. Note which token's logits are *used* vs *stored*, and that prompt tokens' logits are computed and thrown away — except the last one.

---

## When you're done

You have now read a complete engine: loader, tokenizer, transformer, sampler, loop. Two things remain: the exercises (doc 03) — which turn reading into ownership — and the honest admission of what this engine *lacks* compared to llama.cpp: no multi-threading, no GEMM prefill, no GGUF or int4, no batching, no offload. That admission is the Phase 2 syllabus.
