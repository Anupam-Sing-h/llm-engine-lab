# Phase 2 — Core concepts

Seven concepts. Each doc: what it is, the math, how real engines do it, and a **"measure it" drill** you run on your own hardware. One doc per sitting; the drills are the deliverables.

| Doc | Concept | Why it matters |
| --- | --- | --- |
| [01-tokenization.md](01-tokenization.md) | BPE, SentencePiece, greedy matching | The text↔integers boundary; where "the model is dumb about X" bugs live |
| [02-kv-cache.md](02-kv-cache.md) | The cache | The second-biggest consumer of memory after weights; context windows |
| [03-sampling.md](03-sampling.md) | Temperature, top-k, top-p, min-p | The entire "feel" of a model's outputs, in ~40 lines of code |
| [04-quantization.md](04-quantization.md) | int8/int4, groups, the Q-zoo | What lets a 26B model run on a 16 GB machine |
| [05-memory-bandwidth.md](05-memory-bandwidth.md) | Roofline, decode vs prefill, offload cliffs | The physics that decides every "which model fits" question |
| [06-batching.md](06-batching.md) | Continuous batching, PagedAttention | How serving many users differs from chatting alone |
| [07-moe-and-speculative.md](07-moe-and-speculative.md) | Mixture-of-Experts, speculative decoding | The architecture of modern big models (Inkling-style looped MoE) and the trick that beats the bandwidth wall |

**Exit criteria** are in ROADMAP.md: one sentence per concept, from memory, plus each drill's numbers in LOG.md.

Read with `run.c` nearby: every doc points back at the lines you already read and forward at the engines you'll meet in Phases 4–6.
