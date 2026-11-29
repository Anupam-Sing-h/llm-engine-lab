# 07 — MoE and speculative decoding: the two modern attacks on the bandwidth wall

The two ideas behind the model that started your whole investigation — a 26B looped MoE with 5.4B active parameters and a small drafter model shipped alongside it. Both are ways to beat doc 05's formula:

```
tokens/sec ≈ bandwidth / bytes_read_per_token
```

…by changing the denominator: MoE reads *fewer weight bytes per token*; speculative decoding gets *more tokens per weight pass*. Everything else is implementation.

## 1 — Mixture-of-Experts

**Dense model:** every input runs through every weight. 7B parameters → every token touches ~7 GB (at int8).

**MoE model:** the FFN layer is replaced by N "expert" FFNs plus a tiny learned **router**. Per token, per layer: the router scores the input, the **top-k** experts (k = 1–2, e.g. 2 of 8) run, their outputs mix by router weight. Parameters multiply; *active* computation stays small:

```
total params    = what ships on disk and what RAM must hold
active params   = what each token actually multiplies → per-token bytes
```

The trade, precisely:

- **RAM cost follows total.** A 26B model needs ~26B worth of memory no matter how little runs. This — not VRAM speed — is why MoE models are awkward on 8 GB cards and fine on a 16 GB M2: unified memory holds the parameters; the bandwidth per token is what the GPU/metal pipes actually deliver.
- **Speed and quality follow active.** ~5.4B active gives you a ~"5B-class cost" per token while drawing on 26B of learned capacity.
- **The router is load-balanced chaos.** Which experts a token hits depends on content; two consecutive tokens may hit different experts. Serving consequences: KV cache is unaffected (attention usually stays dense), but batched serving sees uneven expert load (a whole research area: dropped tokens, expert parallelism across GPUs).
- **Looped/recycled variants** go further: reuse the *same* expert weights several times per token (a "looped" block) instead of shipping more distinct ones — more capacity per shipped byte, at the cost of doing the loop serially. When you meet "looped MoE" in the wild: same routing idea, weights reused rather than multiplied.

**Why MoE quality holds up:** specialization. Different experts converge on different patterns (code vs prose vs reasoning steps); the router learns which mixture each token needs. Mixtral, DeepSeek-V3, the Inkling lineage — the pattern is "near-dense quality at a fraction of per-token compute," paid for in RAM.

**Drill 1 — the sizing table.** For the 26B total / 5.4B active model, compute on paper: int4 file size (~13–14 GB), RAM to hold it, bytes *touched* per token (~2.7 GB at int4) and predicted tok/s on DDR4 (~10–12), on M2 (~30). Mark: "fits 16 GB M2, borderline, needs the quants from doc 04" — and now you can re-derive, from first principles, every claim in the model's setup guide instead of trusting it.

## 2 — Speculative decoding

Decode emits one token per weights pass — bandwidth-starved (doc 05). But verifying a *guessed* token costs almost nothing extra: batch the guess into the same pass and check whether the big model agrees.

**Draft-then-verify:**

```
draft model (small, e.g. 0.5–1B):  propose k tokens cheaply   ("Once a upon a time")
big model: one forward pass over all k+1 positions           (prefill-shaped! compute-rich)
  → accepts the prefix the big model agrees with, in one bandwidth pass
  → resamples the first disagreement point from the big model's own distribution
repeat
```

The guarantees, which make this elegant rather than hacky:

1. **Output distribution is mathematically identical to the big model decoding alone.** Accepted tokens are checked against the big model's actual probabilities; the correction step resamples from the target distribution. No quality loss, provably — this is *not* distillation or approximation.
2. **Speed = how often drafts get accepted.** Coherent text drafts well: acceptance rates on natural prose reach 60–80%+ for k=3–5 → 1.7–2.5× throughput. Repetition-heavy output (code, lists, JSON, the middle of long explanations) can hit much higher — which is why speculative decoding's speedup *varies during a single generation*, a thing you can feel in a real session.
3. **Cost when drafts fail:** wasted draft compute + the big pass still happened. Bad drafter → slightly slower than plain decode. Drafter choice is an engineering bet on the *content*, and that's why models now ship with official tiny drafters (the `dspark`-style drafter file you saw in the Inkling setup guides) — draft model, target model, and acceptance logic tuned as one unit.

**Variants you'll meet:** n-gram/prompt-lookup decoding (drafter = "the prompt itself"; zero extra model; great for document Q&A and code edits), self-speculative / Medusa-style (extra heads on the big model proposing several tokens at once), and the looped-MoE synergy: a big MoE is *doubly* draft-friendly, since drafts run even cheaper than the (already sparse) target.

**Drill 2 — feel the variance.** If you have any speculative-capable engine with a small + big model pair available: run a factual-QA prompt and a creative-writing prompt, note the reported acceptance rate or tok/s differences. If you don't have a pair locally, do the paper version: write down which prompt type from *your own* recent chats would draft best, and why (repetitive structure vs novel content).

One-sentence exit answers: **"MoE pays RAM for speed: total parameters set the memory bill, active parameters set the per-token bandwidth bill; speculative decoding pays a small model's compute to amortize the big model's bandwidth across several verified tokens, with a provable no-quality-loss guarantee and acceptance rate as the whole ballgame."**
