# 01 — What an LLM actually is

Strip away the product and the UI. A language model is:

> **A file of numbers (weights) plus a rule for multiplying those numbers by other numbers (tokens) to produce a probability distribution over the next token.**

That's the entire object. Everything else — Ollama, LM Studio, llama.cpp — is logistics for getting the numbers into memory and running the rule fast.

## 1. The weights are just floats in a row

Open any checkpoint file in a hex editor and you're looking at an array. A 15M-parameter model is (roughly) 15 million `float32` values laid end to end: 4 bytes each, ~60 MB. Nothing else is in there except a small header describing the layout — how many layers, what dimension, where each tensor starts.

"Loading a model" means: read the file, drop those floats into RAM (or VRAM), remember where each tensor begins. That's it. There is no installation, no compilation, no magic at load time.

Two corollaries you'll use constantly:

- **Model size ≈ parameters × bytes per weight.** fp32 = 4 bytes, fp16/bf16 = 2, int8 = 1, int4 = 0.5. A 7B model is ~28 GB in fp32, ~14 GB in fp16, ~7 GB at int8, ~3.5 GB at int4. This is why quantization (Phase 2, doc 04) is the central trick of local inference.
- **The engine doesn't care where the numbers came from.** Same weights + same input + same sampling = same output, on any engine, on any OS, modulo small numerical differences.

## 2. The forward pass: tokens in, distribution out

The model is a pure function:

```
forward(token ids so far) → probability for every possible next token
```

Feed it `[1, 15496, 11, 616]` and it returns 32,000 numbers (one per vocab entry), the first few of which might be:

```
" Once" 0.31   " Once" 0.19   " The" 0.07   " a" 0.04   ...
```

The two things that surprise people the first time:

- **The model has no state.** It doesn't "remember" the conversation in some hidden store. Everything it knows about the conversation is on the input line, as tokens. This is why context windows exist, why prompts get re-sent, and why long chats "forget" — old tokens fall off the input.
- **The model never outputs text.** It outputs a probability distribution over integers. Turning integers into characters is the tokenizer's job (Phase 2, doc 01), a completely separate, non-magical piece of code.

## 3. The generation loop

Everything an engine does at chat time is this loop:

```
tokens = encode(prompt)              # text → integer ids
append BOS, the "begin" token
loop:
    logits = forward(tokens)         # one pass over every weight
    next   = sample(logits)          # pick one id from the distribution
    tokens.append(next)
    print(decode(next))              # id → text, streamed
    if next == EOS: stop             # "end" token, or length limit reached
```

Three steps, and each is a whole phase of this lab: `forward` is the transformer (Phase 0 doc 02 + Phase 1), `sample` is temperature/top-p (Phase 2 doc 03), `encode/decode` is the tokenizer (Phase 2 doc 01). There is nothing else. Any feature you see in a real product — streaming, stop words, system prompts, chat templates — is a wrapper around this loop.

## 4. What "one token" costs

Here is the single most important fact for everything you will build:

> **Generating one token requires multiplying essentially every weight in the model once.**

Each of the 15M (or 7B, or 26B) numbers participates in one multiply-accumulate per token. The arithmetic is trivial for a modern CPU — the *movement* of the weights from RAM to the CPU is the bottleneck. You can do ~2 floating-point ops per weight byte moved. Modern hardware can execute hundreds of ops in the time it takes to deliver one byte from memory.

So tokens/sec is decided by memory bandwidth, not FLOPs:

```
tokens/sec ≈ effective memory bandwidth (bytes/sec) ÷ bytes of weights per token
```

Worked example, your machines:

| Setup | Bandwidth (approx, effective) | 15M int8 (~16 MB) | 7B Q4 (~3.8 GB) |
| --- | --- | --- | --- |
| Ryzen 7 5800H, DDR4-3200 dual channel | ~35–45 GB/s | ~2,000+ tok/s theory | ~10 tok/s theory |
| GTX 1650 (GDDR6) | ~150–190 GB/s | — | ~45 tok/s, *if it fits in 4 GB* (it barely doesn't) |
| Mac M2 unified memory | ~90–100 GB/s | — | ~25 tok/s |

You will measure real numbers in Phase 1 and 5 and find they're below theory — the gap between theory and measurement is where the actual engineering lives (cache misses, single-thread vs multi-thread, kernel quality).

This one fact also explains everything from Phase 2 doc 05 (why offloading across PCIe is slow), to why MoE models with 26B total but 5.4B *active* parameters run at 5.4B speed while costing 26B of RAM, to why speculative decoding exists (it reuses one bandwidth pass to produce several tokens).

## 5. Parameter counting (do this on paper)

For a Llama-style decoder, per layer you have four attention matrices (Q, K, V, O projections) and three FFN matrices (gate, up, down). Plus one embedding table and one final classifier. Given a config, the count is mechanical. For Stories15M (dim=288, hidden=768, 6 layers, 6 heads, 32000 vocab, embeddings tied to the classifier):

```
embedding:      32000 × 288                    ≈ 9.2M
per layer:
  attention:    288×288 (Wq) + 288×288 (Wk) + 288×288 (Wv) + 288×288 (Wo)
               = 4 × 82,944                     ≈ 0.33M
  ffn:          288×768 × 3                    ≈ 0.66M
  norms:        2 × 288 (tiny)
6 layers:                                      ≈ 6.0M
final norm:     288 (tiny)
total:                                         ≈ 15.2M ✓
```

Notice: **the embedding table is more than half the model.** Small models are mostly embedding; big models are mostly layers. This is also why weight tying (classifier = embedding) exists — it saves a whole second 9M-parameter table.

## Checkpoint questions

Answer without looking back:

1. A checkpoint file for a 3B-parameter model at int4 quantization is about how big? (Do the arithmetic aloud.)
2. Where does a model "store" what you told it five messages ago?
3. Why did the table above say a 7B Q4 model "barely doesn't fit" in the 1650's 4 GB? What else besides weights needs that memory? (Hint: think forward — what per-token scratch space grows with context?)

If question 3 stumped you, good — that's the KV cache, and it's Phase 2 doc 02. You now know exactly why it matters.
