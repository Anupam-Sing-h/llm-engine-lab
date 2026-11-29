# 02 — Transformer anatomy

One document that maps every tensor you will meet in `run.c`, with exact shapes for the model you'll actually run: **Stories15M** (dim=288, hidden_dim=768, 6 layers, 6 heads, 6 KV heads, vocab=32000, seq_len=256, embeddings tied).

Keep this open while reading Phase 1. It is the shape dictionary.

## 1. The block diagram

```
 token id ──> [embedding table] ──> x (288 floats)
                                     │
        ┌────────────────────────────┤  (×6 layers)
        │  x = x + ATTENTION(rmsnorm(x))
        │  x = x + FFN(rmsnorm(x))
        └────────────────────────────┤
                                     │
                     [final rmsnorm] │
                     [classifier] ───┴──> logits (32000 floats)
                                              │
                                        [sample] ──> next token id
```

Two structural facts worth saying out loud before the details:

- **Residual stream.** `x` is a 288-float vector that flows top to bottom. Each sublayer (attention, FFN) does not *replace* `x` — it computes a contribution and **adds** it (`x = x + contribution`). Information from the embedding survives all the way to the end; layers refine it. When you later see `x += ...` in C, this is what it means.
- **Norm-then-project.** Every sublayer normalizes its input first (RMSNorm), then projects. The norm weights are tiny vectors, one per layer, that scale each dimension back up after normalization.

## 2. Attention (the part people find scary; it is two matmuls and a weighted sum)

For a single token, in one layer:

```
xb  = rmsnorm(x, rms_att_weight[l])        # (288)
q   = Wq[l] @ xb   → (288)   = 6 heads × 48 head_size
k   = Wk[l] @ xb   → (288)
v   = Wv[l] @ xb   → (288)
```

Then, per head `h` (6 heads, head_size 48):

```
RoPE: rotate q and k by the position angle           # encodes WHERE the token is
scores[t] = dot(q_h, key[t]_h) / sqrt(48)  for every earlier position t
scores    = softmax(scores)                          # weights that sum to 1
out_h     = Σ_t scores[t] × value[t]_h               # weighted average of past values
```

Concatenate the 6 heads' outputs → `Wo[l] @ (...)` → add to `x`.

What attention *does*: each position builds a query ("what am I looking for?"), every earlier position built a key ("what do I offer?") and a value ("here's my content"). The score is a similarity match; softmax turns matches into a mixture recipe; the output is that mixture of values. That's the whole mechanism. The "attention heads learn relationships" story is what training made of this mechanism — the mechanism itself is the above, verbatim, in every transformer.

**GQA (grouped-query attention).** In big models there are fewer K/V heads than Q heads (e.g. 32 Q heads, 8 KV heads). Groups of Q heads share one K/V head. Why: K and V for every position get *cached* (next document explains the cache), so shrinking K/V heads shrinks the cache 4×. Stories15M has 6 = 6 (no GQA), but you'll see the general formula when you read `run.c`, and real models in Phase 2 doc 02.

**RoPE (rotary position embedding).** Instead of adding a position vector, split each head's 48 dims into 24 (even, odd) pairs and rotate each pair by an angle proportional to position: pair i rotates by `pos × θ_i` where θ declines geometrically across pairs. Attention scores then depend on *relative* position (rotation difference), which is what language wants. `run.c` doesn't even compute the angles — they're **precomputed into the checkpoint** as `freq_cis_real`/`freq_cis_imag` tables of shape (seq_len, head_size/2). Phase 2's bigger engines compute them on the fly; same math.

## 3. FFN (three matmuls and a gate)

```
xb  = rmsnorm(x, rms_ffn_weight[l])       # (288)
up  = W1[l] @ xb   → (768)   hidden
gate = W3[l] @ xb  → (768)   hidden
h   = gelu(up) * gate      elementwise   # SwiGLU-style: gate controls what survives
x   = x + W2[l] @ h          back to 288
```

Per layer this is 3 × 288 × 768 ≈ 0.66M multiplies — twice the cost of attention. FFN is where most parameters (and most compute) live in modern models. The gate structure (multiplying two projections) is why there are *three* matrices, not two.

One historical wrinkle you'll hit in `run.c`: the tinyllamas were trained with **GELU** (Llama 1 style), so `run.c` implements GELU with the tanh approximation. Llama 2+ models use SiLU. Same role, slightly different curve. Read the `gelu()` function and note this — a classic gotcha when porting between model families.

## 4. RMSNorm

LayerNorm subtracts the mean and divides by std-dev. RMSNorm skips the mean part:

```
y = x / sqrt(mean(x²) + 1e-5) * weight
```

Cheaper, works as well, used by every Llama-family model. The `1e-5` epsilon guards against division by zero on dead vectors. The `weight` is a learned per-dimension gain — it's the `rms_att_weight`/`rms_ffn_weight` vectors you'll see in the checkpoint.

## 5. The classifier and weight tying

After the last layer and a final RMSNorm, project `x` up to vocab size:

```
logits = Wcls @ x    # (32000)
```

`Wcls` would be another 32000×288 table — except it's almost always **tied**: the same matrix as the input embedding, read backwards. "Given this internal state, which word *is* this?" reuses the "which word was this" table. In the checkpoint, `run.c` detects tying by checking whether the file has extra bytes after the last tensor. One fewer 9.2M table to ship.

## 6. The full tensor manifest (what's in the checkpoint file, in order)

This is the exact order `run.c` reads them, with Stories15M shapes. This table *is* the file format.

| # | Tensor | Shape | Count | Purpose |
| --- | --- | --- | --- | --- |
| 1 | token embeddings | 32000 × 288 | 9.2M | id → vector |
| 2 | rms_att_weight | 6 × 288 | 1.7K | pre-attention norm gains |
| 3 | Wq | 6 × (288×288) | 0.50M | queries |
| 4 | Wk | 6 × (288×288) | 0.50M | keys |
| 5 | Wv | 6 × (288×288) | 0.50M | values |
| 6 | Wo | 6 × (288×288) | 0.50M | attention output |
| 7 | rms_ffn_weight | 6 × 288 | 1.7K | pre-FFN norm gains |
| 8 | W1 | 6 × (768×288) | 1.33M | FFN up |
| 9 | W2 | 6 × (288×768) | 1.33M | FFN down |
| 10 | W3 | 6 × (768×288) | 1.33M | FFN gate |
| 11 | rms_final_weight | 288 | 288 | final norm gains |
| 12 | freq_cis_real | 256 × 24 | 6K | precomputed RoPE cosines |
| 13 | freq_cis_imag | 256 × 24 | 6K | precomputed RoPE sines |
| 14 | Wcls | 32000 × 288 | (tied) | logits head |

Memorize the *kinds* (embedding, 4 attention matrices, 3 FFN matrices, 2 norm vectors per layer, final norm, RoPE tables, classifier), not the exact order — but notice how the order groups: all attention matrices together, then all FFN matrices, per the code that wrote them.

## Checkpoint questions

1. Why are there three FFN matrices and what does the gate multiplication accomplish that one matrix can't?
2. A model with 32 Q heads and 8 KV heads: how many Q heads share each KV head, and what does that do to KV cache size versus full multi-head?
3. Why is `freq_cis` in the checkpoint at all — what would the engine need if it computed RoPE itself? (Answer when you reach it in `run.c`: just `head_size` and the position.)
4. Walk the residual stream: after layer 3 of 6, what does `x` contain — the embedding, or something else? Say it precisely.
