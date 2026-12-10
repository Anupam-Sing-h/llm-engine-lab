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

## 2. Self-attention

For a single token, in one layer:

```
xb  = rmsnorm(x, rms_att_weight[l])        # (288)
q   = Wq[l] @ xb   → (288)   = 6 heads × 48 head_size
k   = Wk[l] @ xb   → (288)
v   = Wv[l] @ xb   → (288)
```

Then, per head `h` (6 heads, head_size 48):

```
RoPE: rotate q and k by angles for the current position
scores[t] = dot(q_h, key[t]_h) / sqrt(48)  for t = 0 through the current position
scores    = softmax(scores)                          # weights that sum to 1
out_h     = Σ_t scores[t] × value[t]_h               # weighted sum of the visible values
```

Concatenate the 6 heads' outputs → `Wo[l] @ (...)` → add to `x`.

The current query scores each visible key. Softmax gives one weight to each visible position, and the corresponding values supply the vectors to add. Work through all three projections and the weighted sum with two-number vectors in [Follow one attention head](https://anupam-sing-h.github.io/llm-engine-lab/lessons/foundations-one-attention-head.html).

**GQA (grouped-query attention).** In big models there are fewer K/V heads than Q heads (e.g. 32 Q heads, 8 KV heads). Groups of Q heads share one K/V head. The engine caches K and V for every position, so using eight K/V heads instead of 32 cuts the cache to a quarter of its size. Stories15M has 6 = 6 (no GQA). You'll see the general formula in `run.c` and examples from other models in [The KV cache](../phase-2-core-concepts/02-kv-cache.md).

**RoPE (rotary position embedding).** Split each 48-number query and key into 24 pairs of coordinates. Rotate pair `i` by `pos × θ_i`, where the frequency `θ_i` decreases across pairs. When a query meets a key, the dot product sees the difference between their rotations. Upstream `run.c` computes the sines and cosines in `forward`, and the NumPy reference reads them from the checkpoint tables. [Upstream RoPE loop](https://github.com/karpathy/llama2.c/blob/master/run.c#L245-L260)

## 3. FFN (three matmuls and a gate)

```
xb  = rmsnorm(x, rms_ffn_weight[l])       # (288)
gate = W1[l] @ xb  → (768)   hidden
up   = W3[l] @ xb  → (768)   hidden
h   = silu(gate) * up      elementwise   # SwiGLU
x   = x + W2[l] @ h          back to 288
```

Per layer this is 3 × 288 × 768 ≈ 0.66M multiplies — twice the cost of attention. FFN is where most parameters (and most compute) live in modern models. The gate structure (multiplying two projections) is why there are *three* matrices, not two.

For Stories15M, SiLU multiplies each `gate` value by its sigmoid before the elementwise product. [Pinned feed-forward block](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L333-L351)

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

With **weight tying**, `Wcls` reuses the same 32000×288 matrix as the input embedding. The embedding selects one row by token ID. The classifier takes a dot product with every row to produce logits. In this checkpoint format, a positive vocabulary count signals shared weights. A negative count signals a separate classifier, and its magnitude is the vocabulary size. [Upstream checkpoint reader](https://github.com/karpathy/llama2.c/blob/master/run.c#L127-L151)

## 6. The full tensor manifest (what's in the checkpoint file, in order)

The FP32 blocks start after a 28-byte header of seven little-endian signed integers. Their order is `dim, hidden_dim, n_layers, n_heads, n_kv_heads, signed_vocab_size, seq_len`. The table uses Stories15M shapes. The pinned C runner skips the two stored RoPE blocks and calculates the frequencies from the head size. The classifier has a file block only when the vocabulary count is negative.

| # | Tensor | Shape | Count | Purpose |
| --- | --- | --- | --- | --- |
| 1 | token embeddings | 32000 × 288 | 9.2M | id → vector |
| 2 | rms_att_weight | 6 × 288 | 1.7K | pre-attention norm gains |
| 3 | Wq | 6 × (288×288) | 0.50M | queries |
| 4 | Wk | 6 × (288×288) | 0.50M | keys |
| 5 | Wv | 6 × (288×288) | 0.50M | values |
| 6 | Wo | 6 × (288×288) | 0.50M | attention output |
| 7 | rms_ffn_weight | 6 × 288 | 1.7K | pre-FFN norm gains |
| 8 | W1 | 6 × (768×288) | 1.33M | FFN gate with SiLU |
| 9 | W2 | 6 × (288×768) | 1.33M | FFN down |
| 10 | W3 | 6 × (768×288) | 1.33M | FFN up |
| 11 | rms_final_weight | 288 | 288 | final norm gains |
| 12 | freq_cis_real | 256 × 24 | 6K | precomputed RoPE cosines |
| 13 | freq_cis_imag | 256 × 24 | 6K | precomputed RoPE sines |
| 14 | Wcls | 32000 × 288 | (tied) | logits head |

Memorize the *kinds* (embedding, 4 attention matrices, 3 FFN matrices, 2 norm vectors per layer, final norm, RoPE tables, classifier), not the exact order — but notice how the order groups: all attention matrices together, then all FFN matrices, per the code that wrote them.

## Checkpoint questions

1. Why are there three FFN matrices and what does the gate multiplication accomplish that one matrix can't?
2. A model with 32 Q heads and 8 KV heads: how many Q heads share each KV head, and what does that do to KV cache size versus full multi-head?
3. How does the RoPE loop compute an angle for a coordinate pair, and which of Q, K, and V does it rotate?
4. Walk the residual stream: after layer 3 of 6, what does `x` contain — the embedding, or something else? Say it precisely.
