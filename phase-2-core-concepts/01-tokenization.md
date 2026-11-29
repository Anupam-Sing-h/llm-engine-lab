# 01 — Tokenization

The boundary between your text and the model's integers. Small, unglamorous, and the source of a shocking number of "the model is behaving weird" reports.

## 1. Why tokens at all

Characters make sequences long (a 1M-token context is ~4M characters). Words make the vocabulary unbounded (morphology, names, typos, every language). The compromise: **subword units** — frequent strings get their own id (" the", "ing", "un"), rare strings decompose into pieces. Vocab sizes are typically 32k (Llama 1/2, your stories15M) to 128k+ (modern models).

Byte-level schemes (GPT-2 lineage, tiktoken) guarantee every byte sequence is representable — no "unknown token" ever. SentencePiece (Llama lineage) works from normalized text and includes special tokens like `<s>`/`</s>` as ordinary vocab entries with ids 1/2.

## 2. BPE: the real algorithm

**Training:** start with a base vocabulary (bytes). Count all adjacent pairs in the corpus; merge the most frequent pair into a new token; add it to the vocab; repeat ~32,000 times. Each merge is a *rule* ("`t` + `he` → `the`") applied greedily during encoding.

**Encoding:** apply the merge rules in learned order (that's why BPE ids encode merge priority — vocab.bin stores a float *score* per token, which is this priority), or equivalently run the merge loop until no rule applies. Crucially, BPE encoding depends on the *whole training corpus* — which is why a tokenizer is shipped *with* a model and mismatched tokenizers silently corrupt everything.

**The sentencepiece wrinkle:** Llama's tokenizer was trained on text with spaces replaced by a marker character (`▁`), so " the" is one token and "the" (no leading space) is another. This is why a trailing space in a prompt changes the model's next-token distribution measurably, and why "the model got dumber when I added a space" bug reports exist.

## 3. What `run.c` does: greedy longest-match ("fake BPE")

You read it in Phase 1: at each byte position, take the longest vocab string that matches. No merge rules, no scores used at encode time — it approximates BPE output on natural text.

Where it differs from real BPE: pathological cases (long strings of repeated characters, unusual splits) can produce different token sequences than the reference tokenizer would. For TinyStories chat it doesn't matter; for *evals and shared benchmarks* it would, because the same text reaching the model as different integers produces different logits. llama.cpp ships each model's real tokenizer for exactly this reason.

**Drill 1:** Take any short paragraph. Tokenize it three ways and compare id sequences and token counts:
- `run.c`'s tokenizer (add a `-e "text"` debug mode to `my_run.c` that just prints encode output — 15 minutes),
- Hugging Face's tokenizer for Llama 2 if available, or an online tiktoken tokenizer app (GPT-2 lineage, different vocab, same concept),
- by hand with the vocab.bin strings (`python3` + the phase-3 reference loader once you have it).

Note every place the three disagree, and the character/token ratio you observe.

## 4. Special tokens and chat templates

Real models interleave control tokens the model was *trained* to treat specially: ``, ``, turn markers, BOS. A **chat template** is just printf-with-those-tokens:

```
<bos>You are helpful<|end|>Hi<|end|>
```

Two engine-level consequences:

1. The engine must know the template to turn a chat UI into raw text (this is why llama.cpp and friends keep a per-model template in GGUF metadata — Phase 5 doc 01 will show you the key: `tokenizer.chat_template`).
2. Special tokens must be *unforgeable* during encode: text saying `` typed by a user must be split into harmless ordinary tokens, not parsed into control. Look up how your favorite engine handles this ("parse special" vs "don't" flags).

**Drill 2:** In a real engine (LM Studio/Ollama with a small model), enable request/response logging and inspect the *token stream* that a chat actually produced. Find the template, the BOS, and the turn markers in the raw form. You've been using this all along; now you can read it.

## 5. The checklist you'll carry into Phase 3

Your NumPy engine will implement the greedy tokenizer. Known-good behaviors to verify against modified `run.c`:

- BOS prepended once, ids match run.c exactly on the same prompt.
- The leading-space property: `" Once"` and `"Once"` encode differently.
- EOS id 2, and generation stops on it.
- Byte coverage: no crash on any input, no infinite loop on weird bytes (the skip-one-byte fallback).

One-sentence exit answer: **"BPE is merge-priority encoding learned during training; greedy longest-match approximates it on natural text; the tokenizer is part of the model, not a utility."**
