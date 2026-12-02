# 02. The KV cache

In [Lesson 0004](https://anupam-sing-h.github.io/llm-engine-lab/lessons/0004-the-kv-cache.html), step through one attention head, calculate its storage, and share prompt prefixes between two requests.

## What the cache saves

At position `pos`, full causal attention compares the current query with keys at positions `0..pos`. It applies softmax to the scores and computes a weighted sum of the values. Each earlier key and value is already available because its layer computed it when the earlier token was processed. Causal attention prevents future tokens from changing those earlier results.

The engine appends one K/V pair per layer for the current position, then reads the permitted positions including the new pair. A prefix of `T` tokens requires `T` pairs per layer in the cache. A toy replay that rebuilds the K/V pairs for each newest query computes `1 + 2 + … + T` pairs. Cached full attention still scores `1 + 2 + … + T` positions across all `T` queries. This is linear work for the cached K/V projections and quadratic work for the sequence's full attention scores. A real uncached forward pass can also re-run the earlier queries every step.

Prefill processes the prompt and produces the first output token's logits at its last position. Decode feeds chosen IDs back in one at a time. For a prefix of `P` cached positions and `G` new forward steps, full attention scores `P × G + G × (G + 1) / 2` positions per query head during the new steps.

## Compute the cache size

For equally wide K and V stored in the same format, with identical full-attention layers and equal sequence lengths:

```text
KV payload bytes = 2 × layers × KV heads × head size × positions × bytes per element × sequences
```

| Example | Layers | KV heads | Head size | Positions | Format | KV payload for one sequence |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Stories15M | 6 | 6 | 48 | 256 | FP32 | 3,538,944 bytes (3.375 MiB) |
| Illustrative multi-head model | 32 | 32 | 128 | 4,096 | BF16 | 2 GiB |
| Illustrative grouped-query model | 32 | 8 | 128 | 4,096 | BF16 | 512 MiB |
| Same grouped-query model | 32 | 8 | 128 | 8,192 | BF16 | 1 GiB |

Grouped-query attention (GQA) shares each KV head among a group of query heads. With 32 query heads and eight KV heads, four queries share each pair of K and V projections. Multi-query attention shares one KV head. Read the actual counts from the checkpoint's architecture. [GQA paper](https://arxiv.org/abs/2305.13245)

When K and V differ in width or format, compute their byte terms separately. For hybrid attention, use the actual retained length and storage layout of each layer, then sum across layers. Three useful numbers while benchmarking are populated payload, allocated blocks or buffers, and total memory reserved by the engine. Scales, padding, shared prefixes, and preallocated capacity can make them differ.

## Track the right cost in a running engine

- **Context.** Live cache positions include both prompt and generated tokens that have entered a forward pass. Decode's full-attention reads grow with visible history. The cache competes with model weights and temporary buffers for memory.
- **Paging and prefix reuse.** A block table lets a sequence grow across a pool. Two compatible requests can reference the same completed prefix blocks. Reuse saves prefill and storage for the shared part. Each request's new queries can still attend to the prefix. [PagedAttention paper](https://arxiv.org/abs/2309.06180) · [vLLM prefix cache](https://docs.vllm.ai/en/stable/design/prefix_caching/)
- **Kernel traffic.** FlashAttention tiles exact attention and avoids storing a full matrix of intermediate scores in device memory. The persistent K/V cache remains the state for future positions. [FlashAttention paper](https://arxiv.org/abs/2205.14135)
- **Precision and residency.** Quantizing K/V changes the bytes per element and can change outputs. Offloading shifts residency to another memory tier and adds transfers. Sliding-window layers can bound their retained history. Dropping old positions from a full-attention model changes its visible context. [Transformers cache strategies](https://huggingface.co/docs/transformers/kv_cache) · [vLLM quantized KV cache](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/)

## Measure it

1. Run the [offline Python trace](../labs/0004-kv-cache/README.md). Check attention outputs and operation counts for both paths.
2. In [Phase 1 E4](../phase-1-read-llama2c/03-exercises.md), print the two cache allocations for Stories15M. Compare their sum with 3,538,944 bytes if your header matches the table. Record the shape and result in `LOG.md`.
3. In a local engine, hold the model, offload settings, and generated token count fixed. Run a short and a long prompt. Write down prompt token counts, prefill time, decode tokens/s, and peak memory. Use several runs and record the median. Add a separate cold/warm pair to measure prefix reuse. Compare time to first token and the reported hit length.

From memory, explain why the newest query uses earlier K/V pairs, how to find the cache bytes for a GQA layer, and why a long visible prefix still costs time at every full-attention decode step. Then use the same indexing in [NumPy milestone M3](../phase-3-build-numpy/STEPS.md#m3--rope--attention-with-kv-cache-one-layer).
