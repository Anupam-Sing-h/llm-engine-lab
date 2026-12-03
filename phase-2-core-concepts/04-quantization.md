# 04 — Quantization

The technology that makes local inference real. A 26B-parameter model on your 16 GB machines, a 7B on a 4 GB laptop, an 8B at int4 in ~4.5 GB — all of it is this one idea: **store weights as small integers, apply a scale factor, accept a small quality loss that you measure.**

## 1. The basic move

Use [Lesson 0006](https://anupam-sing-h.github.io/llm-engine-lab/lessons/0006-bandwidth-and-quantization.html#quantization) to test one signed int8 group. The [CPU exercise](../labs/0006-bandwidth-quantization/README.md) reconstructs five weights and reports their error before and after changing one magnitude.

A dot product needs the weight's *relative* magnitude, not its full float precision. So: pick a range, map floats into it:

```
group of 32 weights:  subtract nothing / or group mean
scale = absmax / 127            (symmetric int8)
q[i]  = round(x[i] / scale)     (−127..127, one byte each)
```

Dequantize on the fly during matmul: `sum += q[i] × x[i]`, multiply by `scale` per group. In `runq.c`, both the input activations and weights have int8 values and group scales. The inner loop accumulates integer products, then multiplies each group's sum by both scales.

## 2. Why groups (the `GS=32` question from Phase 1)

One scale per whole tensor fails: weight distributions have **outliers** — a few large-magnitude channels that a single scale would force everything else to round near zero. Per-element scales cost more bytes than the weights. Groups of 32–128 elements are the compromise: each outlier corrupts only its own group.

This is the whole modern story of quantization, in three acts:

1. **int8 per-group.** `runq.c` stores int8 values with FP32 group scales. GGUF Q8_0 stores 32 int8 values with an FP16 scale.
2. **int4 per-group** (Q4_0 lineage): ~8× smaller; small but *visible* loss at naive scales; usable for big models.
3. **int4 with smarter scales** (Q4_K, IQ4): the "K" quants reorganize the block — super-blocks of 256 with their own learned/subsampled scales, scale-and-shift terms — squeezing int4's error down to near int8 quality. The **I-quants** (IQ4_XS, IQ3_XXS...) push further with importance-weighted rounding, which is how the community produced the ~6–9 GB Inkling 2 Mini builds you asked about: quantize harder, measure perplexity, stop before quality falls off the cliff.

## 3. Reading the quant zoo (llama.cpp names)

You will see these on every HF model page. Decode them with this table:

| Name | Bits/wt | One-line meaning |
| --- | --- | --- |
| F16 / BF16 | 16 | unquantized reference |
| Q8_0 | 8 | per-32 group int8, fp16 scale — the safe choice |
| Q6_K | 6.56 | K-quant super-blocks, ~negligible loss |
| Q5_K_M / Q5_K_S | ~5.5 | K-quant at 5-bit, M = "mixed" (some tensors kept bigger) |
| **Q4_K_M** | ~4.8 | **the community workhorse** — recommended default for most models |
| Q4_0 | 4.5 | plain per-group int4, older, worse than Q4_K at same size |
| Q3_K_M / IQ3_XXS | ~3.4 / 3.06 | small-model territory; quality loss becomes measurable |
| Q2_K / IQ2 | ~2.6 / 2.2 | "it runs on my laptop" extremes; the 5–7 GB Inkling builds live here; expect real degradation |

The `_M`/`_S` suffixes: which *individual tensors* got the bigger quant — e.g. keep attention projections at Q6 while FFN goes Q4, because layers aren't equally damage-tolerant.

## 4. Where the error goes (and how people measure it)

Quantization error is not uniform noise; it lands hardest on: outlier channels (see groups), the first/last layers (usually exempted — often kept at higher precision), and embeddings/classifier. The measurement standard is **perplexity on a fixed text set**: run the model over held-out text and compare cross-entropy against the fp16 reference. Community quant repos publish these tables; a good Q4_K_M typically scores within a fraction of a percent of fp16 perplexity, which is what "retains 91–96% of performance" claims translate to. **When you download a quant, look for the perplexity table; when a repo doesn't publish one, that is information.**

KV cache can also be quantized (Phase 2 doc 02 §4) — same idea, riskier target, int8 is the sane floor.

## 5. Why this works at all (one paragraph of theory)

LLM weights are famously *not* uniformly distributed: most are tiny, a few are large, and network output is surprisingly robust to small perturbations of the many tiny ones. int4 has 16 levels — plenty to rank "negligible vs slightly-less-negligible" — if each group's few significant weights are placed accurately. The entire K-quant/I-quant research program is "spend the budget you saved on weights, on better scales for the weights that matter." No retraining required for most schemes (GPTQ/AWQ, the *training-based* exception, do a little calibration on sample data — worth reading about, listed in the reading list).

## 6. Measure-it drills

**Drill 1 · Compare FP32 and int8.** Keep the Phase 1 FP32 measurement from `run.c`. For the int8 comparison, build `runq.c` and export its matching int8 checkpoint from the same model weights. Record artifact sizes, compiler flags, prompt, and throughput for both runs in LOG.md. Explain how the scales, classifier traffic, and FP32 cache affect the result.

**Drill 2 — quality, with your own eyes.** In a real engine, run a small model (1–3B) at Q8_0 and at Q4_K_M on the same 10 prompts, same seed/temperature. Note where you can see a difference (usually: rare-token factual precision, longer chains of reasoning). This calibrates your expectations for Q2/Q3.

**Drill 3 — the size table.** For your two machines, compute file sizes for a 7B model at F16, Q8, Q4_K_M, Q3_K_M, IQ2 — and mark the first one that fits in the 1650's 4 GB (remember the KV cache from doc 02!) versus the M2's ~11 GB usable. Now you can read any HF quant list and know what's downloadable *before* downloading it.

One-sentence exit answer: **"Quantization stores weights as small ints with per-group scales because outliers make global scales useless; K/I-quants spend saved bits on smarter scales; perplexity tables, not vibes, decide how far down the ladder a given model can go."**
