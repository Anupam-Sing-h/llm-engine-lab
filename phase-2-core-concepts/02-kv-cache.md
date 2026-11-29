# 02 — The KV cache

The single most load-bearing optimization in inference. Everything about context windows, memory sizing, and half the flags in llama.cpp (`-c`, `-fa`, KV quantization) orbits this one idea.

## 1. The problem it solves

Attention at position `pos` needs K and V for **every** position `0..pos`. Naive approach: recompute K,V for the whole prefix each token:

- Token 200 of generation: recompute 200 K vectors and 200 V vectors per layer per token → total work grows as **O(n²)** over a sequence.
- Worse: recomputing them means multiplying the *input* through Wk/Wv again — you pay weights-traffic you already paid.

The fix: K and V depend only on *which token sat at position t and what the layers did below it* — they don't depend on future tokens. So compute each position's K,V **once**, store it, reuse it forever:

```
kcache[l][t], vcache[l][t]   computed at step t, read at every step > t
```

Generation becomes O(n) total. This is exactly the two big arrays you found in `run.c`'s RunState, and exactly why the score loop only ever *reads* `[0..pos]` and *writes* one slot per step.

## 2. The size formula (memorize; you will use it in every sizing question)

```
KV bytes = 2 (K and V) × n_layers × n_kv_heads × head_size × seq_len × bytes_per_element
```

Worked examples, fp32, seq 4096:

| Model | layers | KV heads | head | KV cache |
| --- | --- | --- | --- | --- |
| Stories15M (tiny) | 6 | 6 | 48 | 3.5 MB |
| Llama-2-7B | 32 | 32 | 128 | **2.1 GB** |
| Llama-2-7B w/ GQA (8 KV heads) | 32 | 8 | 128 | **0.53 GB** |
| Mistral-class w/ GQA | 32 | 8 | 128 | 0.53 GB |

Read that table again with the weights in mind: a 7B Q4 model is ~3.8 GB of weights, and its cache can add another 0.5–2 GB. This is the completion of the Phase 0 question "what else eats VRAM" — and why a "4 GB fits a 7B Q4" claim is wrong in practice.

**GQA exists for this table.** Shrinking 32 KV heads → 8 cuts the cache 4× at negligible quality cost; it was introduced (and `n_kv_heads` added to configs) as a serving-economics move, not a quality move.

## 3. Prefill vs decode, one more time, now with the cache in hand

- **Prefill** (prompt): many tokens at once; each needs its K/V computed; cache gets filled bulk. This is GEMM-shaped (batch over prompt positions) — compute-bound, fast per token.
- **Decode** (generation): one token at a time; one K/V write; a score vector against the whole cache. Memory-bound, slow per token. But note: each decode step also **reads the whole cache** (a few hundred MB in a big model) *in addition to* the weights. At long contexts this term dominates — the "long context slowdown" you feel in real chats is mostly cache reads growing with `pos`.

## 4. What real engines add on top

- **Context window management.** The cache is allocated for `-c` tokens; exceeding it means either truncation, sliding window (evict oldest), or (modern approach) re-processing. GGUF metadata declares the trained maximum; exceeding it degrades output even when the buffer exists.
- **KV quantization.** The cache is K/V floats; quantize to int8 (or int4 with care) → halves/quarters cache memory and traffic. Riskier than weight quantization: attention scores are *outputs of a softmax over these values*, so error compounds across the softmax; still widely used at int8.
- **FlashAttention.** The attention loop in `run.c` materializes a score vector per head. At long contexts the *scores* themselves become the memory problem (seq_len floats per head per step). FlashAttention tiles the computation through registers/SRAM so scores are never materialized in DRAM. A speed and memory win that changes nothing about the math — a pure kernel-engineering trick, and one of the most-cited kernels in the field.
- **PagedAttention** (Phase 2 doc 06): the cache doesn't have to be one contiguous array per sequence.

## 5. Measure-it drills

**Drill 1 — cache arithmetic vs reality.** Take the 110M model (same 6 layers, dim 288): predict KV cache bytes at seq 256 from the formula, then verify against your E4 output from Phase 1. Both numbers in LOG.md.

**Drill 2 — watch the cache grow.** Add to `my_run.c` a per-token stderr print of `pos`. Run 256 tokens. Nothing surprising in the number itself — the point is to *see* one write and `pos` reads happening 6× per token, and connect it to the drill below.

**Drill 3 — long-context slowdown, your copy.** In any real engine, run a small model (1–3B Q4) with a short prompt and a long prompt (~8k tokens of filler). Measure decode tok/s in both cases. The drop you see at long context is cache-read traffic. Record both numbers; you'll re-derive the delta from the formula and find the same order of magnitude.

One-sentence exit answer: **"The KV cache stores each position's K,V once, making generation O(n) instead of O(n²); its size is 2×layers×KV-heads×head_size×context×bytes — the memory line item that decides what fits after weights; GQA, KV quantization, sliding windows and FlashAttention are all attacks on it."**
