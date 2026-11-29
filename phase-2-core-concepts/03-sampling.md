# 03 — Sampling

The model proposes a distribution; sampling decides what you get. ~40 lines of code that control most of what people perceive as a model's "personality," reliability, and creativity. You read `run.c`'s version in Phase 1; here's the full map.

## 1. The stages, in order

```
logits (32000)
  → [modifications: repetition penalty, etc.]
  → temperature: logits / T
  → softmax → probabilities
  → [truncation: top-k, top-p, min-p]
  → renormalize
  → [optional: distillation across candidates]     (llama.cpp: min_p chains here)
  → sample from what remains
```

Order matters. Truncation operates on probabilities; temperature operates on logits; mixing them up is the classic sampler bug (you'll write this correctly in Phase 3, and the exercise below shows why).

## 2. The core three

**Greedy (`T=0`).** Argmax. Deterministic — same prompt, same output, forever. Best for: code, facts, tests. Worst: repetition loops ("the the the"), because the argmax can be a fixed point of the model's own output.

**Temperature.** Divide logits by T before softmax. T<1 sharpens (toward greedy), T>1 flattens (toward uniform). It is *literally* a division — you watched t=2.0 melt down stories15M in Phase 1. Why it works: softmax amplifies logit differences exponentially; scaling logits scales that amplification. Typical: 0.1–0.3 (deterministic-ish), 0.7 (chat default), 1.0+ (creative/chaotic).

**Top-k.** Keep the k most probable, drop the rest. A fixed *count* window — crude, because distributions aren't a fixed width: sometimes the top-3 are all fine continuations; sometimes you need 100.

**Top-p / nucleus.** Keep the smallest set whose cumulative probability ≥ p. An *adaptive* count: peaked distribution → 2–5 tokens kept; flat distribution → hundreds. This is what `run.c` implements (Phase 1 doc 02 §6): sort, accumulate, cut at the crossing entry, renormalize. The crossing-entry detail is load-bearing: with `p = 0.9` and a distribution where one token is 0.89, you keep *two* tokens, not one — otherwise top-p degenerates to greedy on peaked distributions.

## 3. The refinements real engines add

- **Min-p.** Drop tokens below `p_min × P(top token)` (e.g. keep only ≥ 5% of the winner's probability). Robust across temperature in a way top-p isn't; cheap; increasingly a default. llama.cpp has it; `run.c` doesn't.
- **Repetition penalty.** Divide logits of already-generated tokens by a penalty. A hack that partially fixes greedy loops; overused, it creates its own pathology (the model avoiding the right word because it used it once).
- **Typical sampling.** Keep tokens whose surprise is close to the distribution's expected surprise (information-theoretic middle ground). Niche but in llama.cpp.
- **Mirostat.** Adaptively tunes top-p/temperature to hit a target perplexity during generation — the one sampler that changes *its own knobs as it goes*.

## 4. What sampling cannot do

Sampling selects from what the model proposed. If the correct answer is token #47 by probability, no sampler invents it. A "bad sampler" can only reject good candidates, never add new ones. Conversely: temperature 0 doesn't make the model smarter, it makes it *consistent* — and consistently wrong if the distribution's mode is wrong. Perceived quality is model × sampler; when a model "feels dumber after an update," check both layers before blaming either.

**Drill 1 — you already ran it.** Phase 1's E1 sweep and E3 (top-k) outputs: file them next to this doc. You now have, in your own outputs, greedy vs temperature vs top-k vs top-p on the same model and prompt — label which output is which, from the theory alone, without re-reading commands.

**Drill 2 — temperature on a *peaked* model.** Run stories15M greedy 5 times, different prompts. Count distinct outputs. Now a bigger model via a real engine, temperature 0, and note that greedy on bigger models still loops eventually — the failure mode scales, sampling is not optional for long generations.

**Drill 3 — predict-then-verify on the sampler bug.** In your Phase 3 engine (or on paper now): what changes if you truncate *before* temperature instead of after? Consider T=2, top-k=10, and a distribution whose top-10 are within 0.1 of each other. Write the prediction now; verify when your sampler exists. (The truncated set renormalizes to near-uniform; the temperature then barely matters — you've destroyed the tail temperature was supposed to expose.)

One-sentence exit answer: **"Temperature scales logits before softmax; top-k/top-p/min-p then decide which tail of the distribution is even eligible; order and the crossing-entry detail determine whether you implemented sampling or a greedy generator with extra steps."**
