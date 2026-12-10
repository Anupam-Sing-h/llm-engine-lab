# Phase 2 — Core concepts

Read the chapters in the order shown below. The first five have interactive practice, and four also have a lab. Record your drill results as you go.

For tokenization, read [01-tokenization.md](01-tokenization.md), work through [Lesson 0002](../lessons/0002-the-tokenizer.html), then build the [byte-level BPE tokenizer](../labs/0002-tokenizer/README.md).

For sampling, read [03-sampling.md](03-sampling.md), then follow [Lesson 0003](../lessons/0003-softmax-and-sampling.html).

For the KV cache, read [02-kv-cache.md](02-kv-cache.md), follow [Lesson 0004](../lessons/0004-the-kv-cache.html), then build a cache in the [KV cache lab](../labs/0004-kv-cache/README.md).

For prefill, decode, and bandwidth, read [05-memory-bandwidth.md](05-memory-bandwidth.md), follow [Lesson 0005](../lessons/0005-prefill-and-decode.html), then run the [CPU timing lab](../labs/0005-prefill-decode/README.md).

For quantization, read [04-quantization.md](04-quantization.md), follow [Lesson 0006](../lessons/0006-bandwidth-and-quantization.html), then run the [CPU bandwidth and quantization lab](../labs/0006-bandwidth-quantization/README.md).

| Doc | Concept | Why it matters |
| --- | --- | --- |
| [01-tokenization.md](01-tokenization.md) | BPE, SentencePiece, greedy matching | The text↔integers boundary; where "the model is dumb about X" bugs live |
| [03-sampling.md](03-sampling.md) | Temperature, top-k, top-p, min-p | The entire "feel" of a model's outputs, in ~40 lines of code |
| [02-kv-cache.md](02-kv-cache.md) | The cache | The second-biggest consumer of memory after weights; context windows |
| [05-memory-bandwidth.md](05-memory-bandwidth.md) | Roofline, decode vs prefill, offload cliffs | The physics that decides every "which model fits" question |
| [04-quantization.md](04-quantization.md) | int8/int4, groups, the Q-zoo | What lets a 26B model run on a 16 GB machine |
| [06-batching.md](06-batching.md) | Continuous batching, PagedAttention | How serving many users differs from chatting alone |
| [07-moe-and-speculative.md](07-moe-and-speculative.md) | Mixture-of-Experts, speculative decoding | The architecture of modern big models (Inkling-style looped MoE) and the trick that beats the bandwidth wall |

**Exit criteria** are in ROADMAP.md: one sentence per concept, from memory, plus each drill's numbers in LOG.md.

Read with `run.c` nearby: every doc points back at the lines you already read and forward at the engines you'll meet in Phases 4–6.
