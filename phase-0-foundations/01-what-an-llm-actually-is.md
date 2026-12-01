# 01 — What an LLM actually is

> **A language model uses learned weights to score possible next tokens. Each input token ID selects a row of weights called an embedding.**

An inference engine such as llama.cpp loads those weights, processes the prompt, and generates the reply.

## 1. The weights are just floats in a row

The legacy `stories15M.bin` checkpoint begins with seven 32-bit integers. The loader uses those dimensions to locate blocks of fp32 values. At four bytes per weight, 15 million weights occupy about 60 MB.

In upstream `llama2.c`, the loader maps the checkpoint into memory. Each group of weights, or *tensor*, starts at an offset calculated from the header.

Two corollaries you'll use constantly:

- **Model size ≈ parameters × bytes per weight.** fp32 = 4 bytes, fp16/bf16 = 2, int8 = 1, int4 = 0.5. A 7B model is ~28 GB in fp32, ~14 GB in fp16, ~7 GB at int8, ~3.5 GB at int4. This is why quantization (Phase 2, doc 04) is the central trick of local inference.
- **Loading and generating use different amounts of memory.** The engine also needs space for the current sequence and its intermediate calculations.

## 2. What the forward pass returns

At the last position of the prompt, the forward pass produces a vector of raw scores called *logits*.

```
token IDs → model → one logit per vocabulary entry
logits → softmax → probabilities that sum to 1
```

Stories15M produces 32,000 logits. A greedy sampler picks the ID with the highest logit. A sampler that draws at random can apply softmax first. The tokenizer decodes the selected ID into a piece of the response.

The weights stay fixed during generation. The engine keeps keys and values for earlier positions in a **KV cache** so that it can use the prompt again when scoring the next token. The context window limits how many positions are available.

## 3. The generation loop

Follow the cache through one response. This example uses a tokenizer that prepends a beginning-of-sequence token (BOS).

```
prompt_ids = encode(prompt, add_bos=True)
logits, cache = prefill(prompt_ids)   # scores at the last prompt position
while room_for_another_token():
    next_id = sample(logits)
    if next_id == EOS: break
    stream_piece(next_id)             # decode the sampled ID for display
    logits, cache = forward(next_id, cache)
```

To trace the calculations inside `forward`, read Phase 0 doc 02. Phase 2 doc 03 covers sampling, and Phase 2 doc 01 shows how the tokenizer converts between IDs and text.

## 4. What "one token" costs

When a dense model generates one response, each new token uses nearly all its weights. If the weights fit in memory and reading them takes most of the time, you can estimate the rate:

```
tokens/sec ≈ effective memory bandwidth (bytes/sec) ÷ bytes of weights per token
```

Worked example, your machines:

| Lesson 0001 preset | Assumed effective bandwidth | Ideal 7B int4 weights (3.5 GB) |
| --- | --- | --- |
| Ryzen 7 5800H, dual-channel DDR4 | 35 GB/s | 35 ÷ 3.5 = 10 tokens/s |
| GTX 1650 with 4 GB VRAM | 150 GB/s | The weights use all 3.5 GB of the preset's usable budget. |
| Mac M2 with 16 GB unified memory | 85 GB/s | 85 ÷ 3.5 ≈ 24 tokens/s |

Use the numbers as estimates for a single response. Quantization metadata, KV cache traffic, and work buffers affect the rate and how much memory the engine needs. In Phases 1 and 5, compare the estimate with a measurement on your machine.

For a mixture-of-experts model, use the total parameter count to estimate weight storage and the active count to estimate weight traffic per token. At int4, 26B total and 5.4B active give 13 GB to store and about 2.7 GB to read per token, before overhead.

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
3. The GTX preset gives the engine 3.5 GB of usable VRAM. If the weights take all 3.5 GB, where will the engine keep the keys and values for the next token?

If question 3 stumped you, good — that's the KV cache, and it's Phase 2 doc 02. You now know exactly why it matters.
