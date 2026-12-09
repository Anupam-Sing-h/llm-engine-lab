# Inference glossary

Use these definitions while tracing a token through the engine. Each section links to a worked example or a chapter where you can see the term in use.

## Model and text

| Term | Meaning |
| --- | --- |
| Checkpoint | Saved model weights and enough information to load them. A runtime may use a separate tokenizer file. [Read a checkpoint](../phase-1-read-llama2c/02-guided-tour-of-run-c.md#unit-11--checkpoint-and-buffer-lifetimes). |
| Weights or parameters | Values learned during training and read by the network during inference. [See how the engine lays them out](../phase-0-foundations/01-what-an-llm-actually-is.md). |
| Token and token ID | A token is a piece of the tokenizer's vocabulary. The ID is its integer index. A token can encode a word, part of a word, whitespace, bytes, or a control marker. [Try the tokenizer](../lessons/0002-the-tokenizer.html). |
| Embedding | A vector fetched from the embedding table using a token ID as the row index. [Find one value by hand](../phase-0-foundations/03-math-toolkit.md#row-major-indexing). |
| Vocabulary | The set of token IDs the model knows. Its size determines the length of the logits vector at each output position. [Trace the forward pass](../phase-0-foundations/01-what-an-llm-actually-is.md#2-what-the-forward-pass-returns). |

## Forward pass and sampling

| Term | Meaning |
| --- | --- |
| Forward pass | One evaluation of the model on the supplied input positions. Weights stay fixed while the engine computes new activations and scores. [See the transformer stages](../phase-0-foundations/02-transformer-anatomy.md). |
| Activation | An intermediate value computed for a specific input, such as a hidden vector produced by a layer. [Read the tensor shapes](../phase-0-foundations/02-transformer-anatomy.md). |
| Attention | An operation that compares a query against keys, turns those comparisons into weights, and uses the weights to mix the corresponding value vectors. [Follow one attention head](../lessons/foundations-one-attention-head.html). |
| Causal mask | A rule that lets a position attend only to itself and earlier positions. [Check a three-position example](../lessons/foundations-one-attention-head.html#causal-mask-check). |
| FFN | The feed-forward network inside a transformer layer. It transforms each position's hidden vector independently. [Find the FFN weights](../phase-0-foundations/02-transformer-anatomy.md). |
| Logit | One raw score for a candidate next token. [Change a logit and inspect the probabilities](../lessons/0003-softmax-and-sampling.html). |
| Softmax | The transformation that turns scores into nonnegative probabilities that sum to one. [Work through the calculation](../phase-2-core-concepts/03-sampling.md#from-logits-to-a-draw). |
| Sampling | The engine's choice of the next token ID. Greedy decoding chooses the highest score. Temperature, top-k, and top-p shape a random draw. [Try the settings](../lessons/0003-softmax-and-sampling.html). |

## Generation and memory

| Term | Meaning |
| --- | --- |
| Prefill | Processing the prompt positions, storing keys and values, and obtaining the scores used to select the first output token. [Trace the first output](../lessons/0005-prefill-and-decode.html#timeline). |
| Decode | The iterative generation stage. In ordinary autoregressive decoding, each later step consumes the preceding generated token and computes scores for the next one. [Compare prefill and decode](../phase-2-core-concepts/05-memory-bandwidth.md#2-decode-vs-prefill-the-two-regimes). |
| KV cache | Stored key and value vectors per layer and position. Reusing them avoids projecting earlier positions again. The current query still scores the visible keys. [Trace what the cache saves](../phase-2-core-concepts/02-kv-cache.md#what-the-cache-saves). |
| Context window | The supported span of token positions available to a request. Attention policy can restrict which of those positions a query reads. [Size a cache](../lessons/0004-the-kv-cache.html#memory). |
| GQA | Grouped-query attention. Multiple query heads share a key head and a value head, reducing the amount of cached data. [Compare head counts](../phase-2-core-concepts/02-kv-cache.md#compute-the-cache-size). |
| Time to first token | Elapsed time before the first output becomes available. Report where you started the timer, since request, tokenization, model load, and streaming boundaries can differ. [See the timing lab](../labs/0005-prefill-decode/README.md). |
| Decode rate | Subsequent generated IDs divided by the time spent producing them. Report the interval and token count. [See the measured example](../labs/0005-prefill-decode/RESULTS.md#warm-requests). |
| Quantization | Representing values with a lower-precision code, often with a scale for each group. [Quantize five values](../lessons/0006-bandwidth-and-quantization.html#quantization). |
| Memory bandwidth | The rate at which a particular workload transfers bytes. It helps estimate the limit when memory access dominates. [Measure copy bandwidth](../labs/0006-bandwidth-quantization/README.md). |
| GPU offload | Placing some model operations and tensors on the GPU. The best split depends on capacity, the backend, and transfer costs. [Read a measured sweep](../phase-6-contribute/vulkan-offload.md). |
| GGUF | The model container used by llama.cpp for metadata, tensor descriptions, and tensor bytes. [Read the file layout](../phase-5-real-features/01-gguf-format.md). |
