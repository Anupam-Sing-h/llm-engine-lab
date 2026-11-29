# 06 — Batching: how serving differs from chatting

`run.c` serves one user at batch 1. Ollama serving you and three tabs is doing something categorically different. This doc is concept-level — you won't build a server in this lab, but you must be able to read about vLLM/SGLang-class systems without your eyes glazing.

## 1. The economic insight

Decode is bandwidth-bound: one token, one pass over the weights, ~2 FLOPs per byte. The CPU/GPU is *starved*. Now serve 8 simultaneous requests:

```
naive:  8 × (full weights pass)     → 8× the traffic, 8× the time per user
batched: 1 × (weights pass), 8 rows → SAME traffic, 8 outputs
```

Batching converts idle FLOPs into served users at nearly zero marginal cost: read W once, multiply against 8 vectors. The arithmetic intensity *per weight byte* multiplies by batch size — you climb the roofline without touching bandwidth. This is the entire economic basis of inference providers, and it's why a GPU serving 50 users costs barely more than serving 5.

The catch: all 8 requests must be *at the same layer at the same time*, in one big GEMM — which is a scheduling problem, not a math problem.

## 2. The scheduling problem and continuous batching

Requests arrive and leave asynchronously; naive batching waits for a full batch or drains stragglers ("static batching" — padded, wasteful). **Continuous batching** (Orca paper, then vLLM): the scheduler maintains a *slot pool*; at every decode step it packs whatever requests are active, adds arrivals into freed slots immediately, evicts finished ones. No padding waste, no straggler drain. Every serving engine now works this way; the scheduler is the heart of the product.

## 3. PagedAttention: the KV cache stops being an array

From doc 02: each request's KV cache is a contiguous per-sequence array sized for max context → at 4096 context × 32 layers × GQA dims, reserve gigabytes *per slot*, mostly wasted on short requests.

**PagedAttention** treats the cache like OS virtual memory: fixed-size cache *pages*, a per-sequence page table, pages allocated on demand. Fragmentation drops from ~60–80% waste to a few percent; 2–4× more concurrent requests on the same hardware. A pure systems trick (the inspiration is literally OS paging) that changed the serving industry's unit economics overnight — the canonical example that inference engineering is memory systems engineering.

## 4. Prefill/decode interference (the observable symptom)

A server alternates between prefill (compute-bound, big GEMMs, all cores saturated) and decode (bandwidth-bound, thin GEMVs). New request arriving = a big prefill burst = *your* in-flight tokens stutter. Every "the chat pauses when someone else submits a prompt" complaint is this. Mitigations: chunked prefill (slice long prompts into steps interleaved with decodes), prefill/decode separation across GPUs. Now you can diagnose it from the outside.

## 5. Why this matters for a single user

- One user, one request: batching does nothing for you — batch-1 decode stays bandwidth-bound. (This is why "more users make per-user cost fall" and why your personal laptop never benefits.)
- Speculative decoding (doc 07) is the *single-request* version of the same insight: instead of more users per weight pass, get more *tokens* per weight pass.
- Long-context batch-1 still leaves FLOPs idle — llama.cpp's `-b`/`-ub` flags exist for the rare case you can batch your *own* work (e.g. evaluating many completions at once).

**Drill 1 — observe the scheduler.** Run a local server (Ollama or `llama-server`) and issue 3–4 concurrent requests (multiple browser tabs or a tiny script with parallel `curl`s). Watch per-request tok/s vs solo tok/s. Expect: solo ≈ concurrent per-request (the weights pass is shared!), until you hit its concurrency default or RAM ceiling. Record the numbers — batch-1 vs batch-4 is roofline theory, verified.

**Drill 2 — find the ceiling.** Keep adding concurrent requests until per-request tok/s collapses or the server starts queueing (Ollama queues by default — look for the env/setting controlling parallelism). The number where it breaks is your machine's OOM/scheduling point; note what actually ran out (RAM for KV caches — predict it from doc 02's formula first).

One-sentence exit answer: **"Batching shares one weights pass across many sequences, turning idle compute into served users; continuous batching schedules the slots, PagedAttention stops the KV cache from wasting memory, and none of it helps a single user with one request — which is why single-user speed stays a bandwidth problem."**
