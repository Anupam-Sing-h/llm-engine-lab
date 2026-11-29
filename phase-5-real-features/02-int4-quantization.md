# 02 — Int-block quantization, implementer's side

Phase 2 doc 04 was the theory; Phase 4 put a private int8 into your engine. Now make it *interoperable*: implement **Q8_0**, a real llama.cpp quant format, in `nano.c`-style code — and understand why Q8_0 is the design it is.

## 1. Q8_0 exactly

Per **block of 32 weights**:

```
[ 1 × fp16 scale ][ 32 × int8 ]
```

- 34 bytes per 32 weights = 8.5 bits/weight (not the naive 8 — the scale has a cost; larger blocks amortize it better, at quality cost).
- Symmetric: `q[i] = round(x[i] / scale)`, `scale = absmax / 127` stored as **fp16** (not fp32 — one of the format's economies).
- Dequantize inside the matmul: `sum += x[i] * (float)q[i]`, then `dot = sum * scale` — versus run.c's *integer* accumulator with one final rescale. Q8_0 does the rescale per block, outside the inner loop; both schemes are correct, they trade float ops for int ops differently.

Contrast with what you built in Phase 4 (run.c-style: mean-subtraction, integer accumulation). Both are "int8 per-32" — the differences (mean subtraction in/out, integer vs float accumulation, scale dtype) are each a real decision with a real history. You've now implemented two points in that design space; you can *read* a third (below) instead of being intimidated by it.

## 2. Build: Q8_0 in your engine

Two deliverable pieces:

**a) `quantize_q8_0.py`** — a Python tool: read one of your story checkpoints (fp32 `.bin`), emit a toy-format file where each matmul tensor is Q8_0 blocks (your own header, GGUF comes later; reuse your Phase 3 loader). Validate round-trip: dequantized tensors vs originals, report max abs error per tensor. Expect it small but nonzero; *report it* — this is the measured "int8 costs a little" number for your own weights.

**b) Q8_0 matmul in C** — in `nano.c`, a `matmul_q8_0(x, blocks, n_blocks, out)` that walks 32-weight blocks, accumulates, rescales per block. Load your quantized file; run the greedy cross-check from Phase 3's tests: top-5 ids after the prompt should match fp32's, logits close-but-not-exact.

**Acceptance:** a story generated through Q8_0 weights, coherent to the eye; benchmark row added (expect the Phase 4 int8 ratio, ±your layout's overhead — the fp16 scale halves scale traffic, a small extra win).

## 3. Read the real thing (no build)

In llama.cpp source (Phase 6 builds it anyway; browse on GitHub today), find: `GGML_TYPE_Q8_0` in the type table, `quantize_row_q8_0`, and `dequantize_row_q8_0`. Then *skim* — no full read — `ggml/src/ggml-common.h`'s quant tables and one K-quant's block layout (Q4_K: super-blocks of 256, scales quantized to 6 bits, an extra per-block shift — every Phase 2 doc 04 §2 sentence, as code). Goal: pattern-match, not memorize. You should come away saying: "these are my block loops, with more state per block and a lookup table for levels." That sentence is the whole point of this lab's read-build alternation.

## 4. The one experiment that pays for the phase

**Quality floor hunting.** In your Python quantizer, implement Q4_0 (same block shape, 16 levels: 2 nibbles/byte... plus fp16 scale → 18 bytes/32 weights). Run the dequantize-and-compare over the same tensors, and — the actual experiment — generate with the Q4 weights (your engine makes this a 10-minute switch). Judge output quality side by side with Q8 and fp32 on 5 fixed prompts, *and* record per-tensor max-error stats.

Now you have reproduced, at toy scale and first-hand, the entire community quant-ladder debate from Phase 2 doc 04 §3: Q8 ≈ fp32, Q4 visibly dumber *at naive scales* — and you know exactly what code changes (K-quant super-blocks, importance-weighted rounding) exist to close that gap, without needing to implement them to understand them.

## Deliverables

1. Q8_0 round-trip error table + Q8_0 benchmark row in LOG.md.
2. Q4_0 quality observation: 3 prompts × 3 formats, side by side, one sentence each.
3. The exit sentence: *"A quant format is a block layout plus a rescale placement; Q8_0 is 32 weights + one fp16 scale dequantized inside the dot product, and everything in the Q-zoo is this with more per-block state."*
