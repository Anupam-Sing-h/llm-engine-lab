# STEPS — milestones M0 to M7

Each milestone: the goal, the method, the acceptance test. Run tests from `work/` with the Phase 1 model paths. Keep `LOG.md` updated with each acceptance result.

Conventions used below (match the stubs):
- `C` — the config dict (7 keys), `w` — the weight dict from your loader.
- All matmuls are `W @ x` with `W` stored `(out, in)`.
- The KV cache is `[n_layers, seq_len, kv_dim]` × 2.
- Tokenizer works on **bytes** (vocab strings are raw bytes; UTF-8 assembly is a separate concern).

---

## M0 — Load the checkpoint and print the config

**Goal:** read the 7-int header, every tensor in Phase 0 doc 02 §6 order, detect weight tying.

**Acceptance test:**

```
dim=288 hidden_dim=768 n_layers=6 n_heads=6 n_kv_heads=6 vocab_size=32000 seq_len=256
shared classifier: True
emb shape (32000, 288), wq shape (6, 288, 288), w1 shape (6, 768, 288)
```

Gotcha protection: verify the *total* floats you read equals `(file_size − 36 bytes) / 4` before you trust anything else. A mis-ordered tensor load still "works" — until M4, where it produces garbage; the byte-count check catches it now.

## M1 — rmsnorm, gelu, softmax

**Method:** implement per Phase 0 doc 03 §2. These three are pure functions — test them in isolation.

**Acceptance tests:**
- `rmsnorm(np.ones(288), np.full(288, 2.0))` → verify by hand on 4 elements first.
- `softmax([1000, 1001, 999])` → must not overflow; verify it equals softmax of `[0, 1, -1]`.
- `gelu(0) == 0`, `gelu(1) ≈ 0.841` (compare against `0.5*1*(1+tanh(...))` by hand).

## M2 — One matmul, verified against run.c

**Goal:** `w['wq'][0] @ xb` must match the C engine's first-layer Q projection.

**Method:** run `my_run.c` (Phase 1 E2 probe) on the prompt `One day`; your probe prints top-5 *logits* at the end of the prompt — for M2, extend your own probe: temporarily modify `my_run.c` to dump `x` (post-rmsnorm) and `q = wq[0] @ x` at `pos=0` to stderr (10 lines of C you can write by now). Compare element-wise.

**Acceptance test:** max absolute difference < 1e-4 (fp32 rounding across different summation orders — NumPy pairwise sums, C loops sequentially — a tiny mismatch is expected and educational: same math, different rounding).

## M3 — RoPE + attention with KV cache, one layer

**Goal:** implement the rotation (from the checkpoint's precomputed `rope_re`/`rope_im` tables) and the per-head attention loop with cache reads `[0..pos]`.

**Acceptance tests:**
- RoPE at `pos=0`: rotations by angle 0 → q unchanged. At `pos=1`, verify one (even, odd) pair by hand against the table values.
- Feed tokens `[BOS, "One"]` through one layer's attention; dump `x` after the residual add and compare against the same dump from modified `my_run.c` for the first 8 positions: max diff < 1e-3 (attention involves softmaxes; tolerance grows slightly with M2's).

**The bug you will probably hit:** off-by-one in the cache slice (`[0:pos]` vs `[0:pos+1]`) — the current token's K/V must be *included* in its own attention. Symptom: coherent-ish output that degrades on longer contexts. The acceptance test above catches it at position 1 already if you look closely at `pos=1` scores (should have exactly 2 entries, not 1).

## M4 — Full forward pass

**Goal:** all 6 layers + final norm + classifier. `logits = forward(token_sequence)`.

**Acceptance test:** cosine similarity of your logits vs `my_run.c`'s probe at end-of-prompt > **0.999**, and the top-5 token *ids* identical. Not bit-exact: `run.c` quantizes matmul weights to int8 at load; your NumPy engine runs fp32. This is the single most instructive tolerance in the lab — you are observing, in your own outputs, doc 04's "int8 costs a little accuracy" *and* doc 05's "quantize for speed, not exactness," at once.

If similarity is high but not 0.999: check gelu-vs-silu, RoPE pair order, and the FFN gate order (`gelu(w1@x) * (w3@x)` — note which matrix is inside the nonlinearity).

## M5 — Tokenizer

**Goal:** greedy longest-match encode + the pending-buffer decode, matching `run.c` ids exactly.

**Acceptance tests:**
- `encode("One day, a little girl named Lily")` → identical id list to a debug print from `my_run.c` (add the `-e` flag if you didn't in Phase 2 Drill 1).
- BOS=1 prepended, EOS=2 handled.
- Decode assembles multi-byte UTF-8 via the pending buffer: encode/decode round-trips `"héllo wörld"`.

## M6 — Sampling + the generate loop

**Goal:** temperature, top-p (with the crossing-entry inclusion — Phase 2 doc 03), seeded RNG; the loop from Phase 0 doc 01 §3.

**Acceptance tests:**
- Greedy (`-t 0`): first 10 generated ids match `my_run.c` greedy for ~5–15 tokens before diverging (fp32-vs-int8 again — *know why*, write it in LOG.md).
- `-t 0.8 -p 0.9 --seed 42`: reproducible run-to-run.
- A full 200-token story, printed with streaming decode, coherent.

## M7 — Measure

**Goal:** tokens/sec for your NumPy engine.

**Acceptance test:** the number, plus one paragraph in LOG.md answering: why is NumPy within a small factor of C for this model (hint: dot products are memory-bound, and NumPy dispatches them to the same BLAS-optimized loops C code gets from `-O2`… measure and find out whether that's actually true on your machine — the *measured* answer is the deliverable, not the expected one). Also: prompt-length scaling (feed a 200-token prompt, watch prefill cost — near-instant; that's GEMM-shaped batch behavior in NumPy, same as doc 05 §2).

---

## After M7

You own a working engine you built. The remaining gaps vs a real engine: it's NumPy-slow to load, single-shot, and fp32-only. Phase 4 ports it to C (and adds run.c's int8 trick yourself); Phase 5 gives it GGUF + int4 + GPU. All three start from this file. Keep it.
