# 03 — Math toolkit

The arithmetic an engine actually performs is a short list. Every "new method" you'll meet later (quantization, batching, speculative decoding) is an optimization *around* this list, not new math.

## 1. Matrix-vector multiplication is 95% of everything

Decode-time, a transformer does one shape of operation over and over:

```
y = W @ x        W: (out, in) floats, x: (in,) → y: (out,)
y[i] = Σ_j W[i][j] × x[j]
```

- The weight matrix is stored **row-major**: row `i` of `W` is contiguous in memory, and computing `y[i]` is a **dot product** of that row with `x`.
- (out, in) layout means "one output row per dot product." When you read `wq[l] @ x` in Python or `matmul(wq[l], x, ...)` in C, this is the shape underneath.
- One pass over `W` uses `out × in` multiply-adds and reads `out × in × bytes_per_weight` bytes of weights.

**GEMV and GEMM.** Multiplying a matrix by one vector is a matrix-vector product (GEMV). In a batch-one decode step, the engine may spend most of its time reading the weights for that vector. A matrix-matrix product (GEMM) can process multiple positions together and reuse weights across them. This raises the work per byte and can shift the limit toward compute. The actual limit depends on the kernel, prompt length, and hardware. The teaching CPU engine processes prompt positions one at a time. [See the prefill and decode comparison](../phase-2-core-concepts/05-memory-bandwidth.md#2-decode-vs-prefill-the-two-regimes).

### Row-major indexing

Treat each row of this 2 × 3 matrix as an embedding. Token ID `1` selects the second row. Before running the programs, predict the value at feature `2` and its offset from the start of the matrix in elements and in bytes. Use zero-based indices and four bytes per float.

```text
           feature 0   1   2
token 0            2   3   5
token 1            7  11  13
```

Row-major storage puts each complete row before the next one. The element offset is `row * columns + column`. A stride is the distance you move for one step along an axis. Here the row stride is `3 * 4 = 12` bytes and the column stride is `4` bytes. The whole matrix takes `2 * 3 * 4 = 24` bytes.

From the repository root in WSL or macOS, run both programs. Python uses its standard library.

```bash
python3 labs/row-major/matrix.py
probe=$(mktemp)
cc -std=c11 -Wall -Wextra -o "$probe" labs/row-major/matrix.c && "$probe"
rm -- "$probe"
```

Python uses `array("f")` for contiguous native floats and views that same buffer as two dimensions. The program uses the view's byte strides to find the flat index, then prints the value through both views. C uses a flat `float` array. `weights + token_id * COLS` points to the first element of the selected row. Adding `feature` moves to the selected cell. Subtracting the two pointers `cell - weights` counts elements. Multiplying by `sizeof *cell` converts that count to bytes.

Open the [run record](../labs/row-major/RESULTS.md) after making your prediction. Then set `feature` to `0` in both programs, predict the new offsets and value, and run them again. Keep `token_id` at `1`.

Multiply the same matrix by `[1, 0, -1]` on paper. Each output entry is the first value in its row minus the last, so check your result against `[2 - 5, 7 - 13]`.

1. If you step down one row and stay in the same column, how many elements and bytes do you move?
2. If each element takes two bytes, what stays the same about the index and what changes about the byte offset?

Next, [follow one attention head](https://anupam-sing-h.github.io/llm-engine-lab/lessons/foundations-one-attention-head.html) in unit 0.3.

## 2. The supporting cast

- **Stable softmax.** Never exponentiate raw logits: `softmax(x) = exp(x - max(x)) / Σ exp(x - max(x))`. Subtracting the max prevents overflow; the result is identical mathematically. `run.c` does this; so does every engine. Find it when you read.
- **RMSNorm.** `x / sqrt(mean(x²) + 1e-5) * g`. One reduction, one broadcast multiply. (Phase 0 doc 02 §4.)
- **RoPE rotation.** 2-D rotations of (even, odd) pairs: `(x0·cos − x1·sin, x0·sin + x1·cos)`. Nothing more.
- **SiLU.** Stories15M uses this elementwise gate. Multiply each gate projection value by its sigmoid.

If you can implement dot product, stable softmax, RMSNorm, and a 2×2 rotation, you can implement the entire forward pass. That's Phase 3's actual syllabus.

## 3. Numerical formats (the memory lever)

| Format | Bytes/weight | Notes |
| --- | --- | --- |
| float32 | 4 | Training default; what small checkpoints ship |
| float16 | 2 | Half memory; range issues (overflow near 65k) |
| bfloat16 | 2 | FP32-like exponent range, fewer fraction bits than FP16 |
| int8 | 1 | 256 levels; needs a per-group scale (Phase 2 doc 04) |
| int4 | 0.5 | 16 levels; the workhorse of local inference (Q4_K_M etc.) |

Upstream `run.c` maps FP32 checkpoint weights and uses float multiplication. Its companion `runq.c` maps already-quantized int8 weights and their scales, then quantizes activations for grouped multiplication. GGUF can store several formats in one file, and llama.cpp selects kernels for their stored types. Phase 5 covers block formats in detail. [FP32 loader](https://github.com/karpathy/llama2.c/blob/master/run.c#L139-L167) · [Quantized loader](https://github.com/karpathy/llama2.c/blob/master/runq.c#L175-L200)

## 4. The roofline model (why all speed talk is bandwidth talk)

Every kernel is limited by whichever of two walls it hits first:

```
arithmetic intensity = FLOPs performed ÷ bytes moved
machine balance      = peak FLOPs/s ÷ peak bytes/s
```

If intensity < balance → **memory-bound** (CPU idles waiting for data). If intensity > balance → **compute-bound** (memory waits for CPU).

Run the numbers for decode on the Ryzen CPU:

- A dot-product FMA pair per weight: ~2 FLOPs per 4 bytes (fp32) → intensity ≈ 0.5 FLOP/byte.
- A Ryzen 7 5800H core: ~100+ GFLOP/s available, fed by ~20–40 GB/s effective DRAM bandwidth → machine balance ≈ 3–5 FLOP/byte.
- 0.5 < 3 → **memory-bound, by a factor of ~6–10.** The CPU spends most of decode idle. FLOPs are nearly free; bytes are the currency.

So the entire performance playbook for decode is: *reduce bytes per token* (quantize: fp32→int8→int4 halves and halves again), or *increase delivered bandwidth* (better kernels, batch many requests per weight pass, speculative decoding: several tokens per weight pass). Every phase of this lab after Phase 2 is one of those two moves.

**Where compute does matter:** prefill (batch dimension makes W reusable → intensity climbs), training, and the GTX 1650's ~4 TFLOPs fp32 — which is why a 4 GB GPU still screams through prompt processing even though it can't hold big weights.

## 5. The formula you'll use all lab long

```
decode tokens/sec ≈ effective bandwidth × (bytes moved per weight element)⁻¹ / bytes of weights
```

More precisely, bytes per token = Σ (tensor bytes that get touched). For an int8-quantized Stories15M: ~15 MB + KV cache reads (small) + logits head (32000 × 288 × 1 byte if quantized, 37 MB if not — notice the classifier can cost more than the layers!). On a laptop at an effective 30 GB/s, that predicts hundreds to ~2000 tok/s for the tiny model and ~8–12 tok/s for a 7B Q4 on CPU. Measure both in Phase 1 and Phase 5; the deviation between theory and your measurement is the syllabus.

## Checkpoint questions

1. Why is subtracting the max inside softmax required, and what breaks numerically without it?
2. GEMV vs GEMM: which one is prompt processing, and why does the same hardware feel 100× faster on a long prompt than on the tokens that follow?
3. If you int8-quantize weights but keep the fp32 classifier, roughly what fraction of per-token bytes does the classifier cost for Stories15M? (Answers doc 05 §5's numbers.)
4. A friend says "get a faster CPU and generation will speed up." What's wrong with that claim on CPU-only decode, and when *would* they be right?
