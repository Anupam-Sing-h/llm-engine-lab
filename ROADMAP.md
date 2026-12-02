# Roadmap

The curriculum in one page. Each phase has a goal, a deliverable, and **exit criteria** — questions you must answer without looking anything up. If you can't, you're not done.

Phases 0–2 are the "read first" half. Phases 3–6 are the "build second" half. The dependency is strict: every build phase reuses a concept you were only supposed to have read about earlier.

```
phase-0 ──> phase-1 ──> phase-2 ──> phase-3 ──> phase-4 ──> phase-5 ──> phase-6
foundations  read        core        build       port to C   real        contribute
             llama2.c    concepts    (NumPy)                 features
```

## Phase 0 — Foundations

**Goal:** hold the whole picture of what "running a model" means, plus a working build environment.

**Deliverable:** built `run.c` from scratch, ran a model, environment documented in LOG.md.

**Exit criteria:**
- Explain what a checkpoint file physically contains and what happens, byte by byte, from double-clicking `run` to the first generated token.
- Given a Llama-style config (dim, hidden_dim, layers, heads, vocab), compute the parameter count by hand.
- Say why generating a token costs one full pass over the weights, and why that makes decode *memory-bandwidth-bound* rather than compute-bound.

## Phase 1 — Read llama2.c

**Goal:** read a complete engine top to bottom until every function is boring.

**Deliverable:** annotated copy of `run.c` (or margin notes) and completed exercises from `03-exercises.md`, including the modified `run.c` that prints top-5 logits (you will reuse this in Phase 3 as a cross-check tool).

**Exit criteria:**
- Draw the call graph of `run.c` from memory: `main` → `generate` → `forward` → helpers.
- Walk through one token's forward pass naming every tensor and its shape for Stories15M (dim=288, 6 heads, 6 layers, vocab=32000, seq_len=256).
- Explain why `run.c` quantizes weights at load time, why the KV cache has the size it has, and how top-p sampling is implemented.

## Phase 2 — Core concepts

**Goal:** own the seven concepts every real engine is built from.

**Deliverable:** one page of notes per concept doc, each with its "measure it" drill completed.

**Exit criteria (one sentence each, from memory):**
- Why greedy longest-match tokenization is "fake BPE" and what real BPE adds.
- Why the KV cache makes K/V projections linear in sequence length while full attention still scores a growing prefix, and how to compute the cache's size.
- What temperature, top-k and top-p each do to the distribution and when each fails.
- How int8 group quantization works, where its error comes from, and what Q4_K_M buys you over Q4_0.
- Why tokens/sec ≈ bandwidth ÷ model bytes, and why prefill behaves differently from decode.
- Why serving (continuous batching) is a different problem from single-user chat.
- How MoE changes the cost model (total vs active parameters) and why speculative decoding amortizes bandwidth.

## Phase 3 — Build the NumPy engine

**Goal:** rebuild what you read, in pure NumPy, with nothing hidden.

**Deliverable:** `work/engine_stubs.py` completed into a working engine that generates coherent TinyStories text and cross-checks against modified `run.c`.

**Exit criteria:**
- Generate a full story with your own forward pass, tokenizer, and sampler.
- First-step logits match modified `run.c` with cosine similarity > 0.999 (run.c quantizes; perfect bit-match is not expected — explain why).
- Explain every line of your own engine — you wrote it, so this should be trivial. If it isn't, you copied too much.

## Phase 4 — Port to C

**Goal:** the same engine in C, plus a speedup via int8 quantization-at-load.

**Deliverable:** `nano.c`, single file, with a benchmark table: NumPy vs C-float32 vs C-int8 vs llama2.c.

**Exit criteria:**
- Greedy decode matches your NumPy engine (both float32 — explain why near-bit-exact match is possible here but not against run.c).
- A written explanation of where the int8 speedup comes from, backed by your own measurements.

## Phase 5 — Real engine features

**Goal:** touch the three features that separate a toy from a real engine: GGUF, int4-class quantization, GPU offload.

**Deliverable:** a GGUF metadata dumper; Q8_0 support in your C engine; an offload sweep on the GTX 1650 with a plot of tokens/sec vs `-ngl`.

**Exit criteria:**
- Parse any GGUF file's header, metadata, and tensor directory by hand (spec in hand, code yours).
- Explain Q8_0 blocks and dequantize-inside-matmul.
- Explain the offload cliff you measured: which layers fit in 4 GB, why tokens/sec jumps where it does, and what PCIe costs per token.

## Phase 6 — Contribute

**Goal:** become a productive outsider in a real engine repo.

**Deliverable:** llama.cpp built from source on your machine (CPU and CUDA), a passing local test suite, and either a merged/submitted PR or a concrete issue investigation; optionally the MLX path on the M2.

**Exit criteria:**
- Navigate the llama.cpp tree without a map.
- Describe a concrete change you could make and why it belongs in the repo.

## Cadence

At ~5 focused hours per week: Phases 0–1 in two weeks, Phase 2 in two, Phases 3–4 in three, Phase 5 in two. Phase 6 is open-ended — it's the rest of the hobby if you want it.

When a phase takes longer than planned, that's information, not failure. Write the friction down in LOG.md; it usually means a Phase 0/1 concept is shakier than you thought. Go back, re-read, continue.
