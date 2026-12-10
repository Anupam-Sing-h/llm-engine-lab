# Reading list by topic

The course chapters and exercises give you everything you need for the core path. Use these sources when you want another explanation, the original paper, or the implementation behind a technique.

## Foundations and the first run

| Source | Where to start |
| --- | --- |
| [3Blue1Brown, But what is a GPT?](https://www.youtube.com/watch?v=wjZofJX0v4M) | Watch alongside [Lesson 0001](../lessons/0001-what-actually-happens-when-you-run-a-model.html) for a visual explanation of embeddings, layers, and next-token predictions. |
| [PyTorch, Introduction to tensors](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html) | Read the section on tensor attributes for a second explanation of shape, dtype, and device. Pair it with the [math toolkit](../phase-0-foundations/03-math-toolkit.md). |
| [Vaswani et al., Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Read section 3.2 after [the one-head walkthrough](../lessons/foundations-one-attention-head.html). Match the scaled dot product, mask, and softmax to the worked numbers. |
| [Touvron et al., Llama 2](https://arxiv.org/abs/2307.09288) | Read the architecture section after [Transformer anatomy](../phase-0-foundations/02-transformer-anatomy.md). Identify which defaults and grouped-query configurations the authors use. |
| [Karpathy, pinned llama2.c source](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c) | Open `run.c` beside the [guided tour](../phase-1-read-llama2c/02-guided-tour-of-run-c.md). Start with the checkpoint loader and the generation loop. |
| [Karpathy, Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) | Use the attention and forward-pass portions as a code walkthrough after the Foundations chapters. The video also covers training. |

## Tokens and sampling

| Source | Where to start |
| --- | --- |
| [Hugging Face, Byte-pair encoding](https://huggingface.co/learn/llm-course/en/chapter6/5) | Work through one additional BPE merge sequence after [the tokenizer lesson](../lessons/0002-the-tokenizer.html). |
| [Hugging Face, Tokenizers pipeline](https://huggingface.co/docs/tokenizers/main/guides/pipeline) | Look at normalization, pre-tokenization, the model, and post-processing. Identify which stage answers a specific tokenizer debugging question. |
| [OpenAI, GPT-2 encoder](https://github.com/openai/gpt-2/blob/master/src/encoder.py) and [tiktoken](https://github.com/openai/tiktoken/blob/main/tiktoken/core.py) | Compare the byte mapping and merge ranks in GPT-2 with the treatment of allowed special tokens in tiktoken. |
| [Kudo and Richardson, SentencePiece](https://arxiv.org/abs/1808.06226) | Read the introduction to see why the library trains directly on raw text and how it represents spaces. |
| [Holtzman et al., The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) | Read the nucleus sampling section after [the sampling exercise](../lessons/0003-softmax-and-sampling.html). Follow how the candidate count varies with the cumulative probability. |

## Attention, cache, and serving

| Source | Where to start |
| --- | --- |
| [Hugging Face, Caching](https://huggingface.co/docs/transformers/main/cache_explanation) | Read how new keys and values join the cache. Compare with [the four-position cache exercise](../labs/0004-kv-cache/README.md). |
| [Ainslie et al., Grouped-query attention](https://arxiv.org/abs/2305.13245) | Use the diagram to count KV heads for multi-head, grouped-query, and multi-query attention. Feed each count into [the cache calculator](../lessons/0004-the-kv-cache.html#memory). |
| [Karpathy, pinned generation loop](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L727-L779) | Find the decision to consume a known prompt ID or sample a new one. Pair it with [the timing lesson](../lessons/0005-prefill-and-decode.html). |
| [Dao et al., FlashAttention](https://arxiv.org/abs/2205.14135) | Start with the introduction and tiling diagram. Track which intermediate data crosses memory levels. |
| [Kwon et al., PagedAttention and vLLM](https://arxiv.org/abs/2309.06180) | Read the block-allocation diagrams after [batching and serving](../phase-2-core-concepts/06-batching.md). Locate where sharing a block saves physical storage. |
| [Jiang et al., Mixtral of Experts](https://arxiv.org/abs/2401.04088) | Read the architecture section. Distinguish the number of experts stored from the number selected per token. |
| [Leviathan et al., Speculative decoding](https://proceedings.mlr.press/v202/leviathan23a.html) | Read the acceptance rule after [the course's draft verification exercise](../phase-2-core-concepts/07-moe-and-speculative.md). The rule is what preserves the target distribution in the paper's algorithm. |

## Bandwidth, quantization, and real runtimes

| Source | Where to start |
| --- | --- |
| [Williams et al., Roofline model](https://escholarship.org/uc/item/78h8v7mr) | Read the model and its diagram alongside [the bandwidth chapter](../phase-2-core-concepts/05-memory-bandwidth.md). The compute and bandwidth ceilings are limits to compare with measurements. |
| [Dettmers et al., LLM.int8!](https://arxiv.org/abs/2208.07339) | Read how the method handles outlier features after [quantizing the teaching vector](../lessons/0006-bandwidth-and-quantization.html#quantization). Compare its mixed-precision treatment with the lab's single shared scale. |
| [Frantar et al., GPTQ](https://arxiv.org/abs/2210.17323) | Read the motivation for using approximate second-order information to quantize trained weights. Pair it with [the course quantization chapter](../phase-2-core-concepts/04-quantization.md). |
| [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) | Keep the format tables open while [reading the GGUF file layout](../phase-5-real-features/01-gguf-format.md). Check the key-value fields, tensor metadata, and alignment. |
| [NVIDIA, Writing CUDA kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) | Read the global-memory examples to see how a kernel's access pattern affects the traffic it generates. Pair it with [GPU offload](../phase-5-real-features/03-gpu-offload.md) when following the CUDA track. |
| [llama.cpp build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) and [MLX-LM](https://github.com/ml-explore/mlx-lm) | Use the build guide to choose a backend. On Apple silicon, read the MLX-LM prompt cache instructions alongside [the reused-prefix run](../phase-5-real-features/mlx.md). |

For more videos and source repositories, see the [course resource notes](../RESOURCES.md). For exact course commands and measured data, see the [labs and recorded results](labs-and-results.md).
