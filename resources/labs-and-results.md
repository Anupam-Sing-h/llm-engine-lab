# Labs and recorded results

Use the interactive lesson to make a prediction. Run the exercise when you have the tools, then compare your answer with the recorded result. The browser activities and worked examples let you start on a phone or a computer without installing a model.

## Get the course files

For terminal exercises, clone the course repository once and run commands from its root unless the exercise specifies another directory.

```sh
git clone https://github.com/Anupam-Sing-h/llm-engine-lab.git
cd llm-engine-lab
```

The [CPU runner setup](../phase-0-foundations/04-environment-setup-windows.md) covers Git and the C toolchain. Follow the directions in each lab for Python, model files, and any additional dependencies it needs.

## Foundations and the first run

| Exercise | What to check | Recorded result |
| --- | --- | --- |
| [Follow one token through the model](../lessons/0001-what-actually-happens-when-you-run-a-model.html) | Name the step that turns a token ID into an embedding and the step that turns scores into a new ID. | [First Stories15M runs](../phase-1-read-llama2c/FIRST-RUN-RESULTS.md) |
| [Index a row of weights](../phase-0-foundations/03-math-toolkit.md#row-major-indexing) | Compute the flat index first. Multiply the index by the element width to get the byte offset. | [Python and C output](../labs/row-major/RESULTS.md) |
| [Follow one attention head](../lessons/foundations-one-attention-head.html) | Calculate the query-key scores, then predict the weight of a masked future position. | [Attention and first-run checks](../phase-1-read-llama2c/FIRST-RUN-RESULTS.md) |
| [Run the CPU engine](../phase-1-read-llama2c/01-first-run.md) | Compare a fixed prompt under greedy sampling and seeded random sampling. | [Pinned FP32 parity baseline](../phase-3-build-numpy/tests/RESULTS.md) |

## Core concepts

| Lesson | Exercise | Recorded result |
| --- | --- | --- |
| [The tokenizer](../lessons/0002-the-tokenizer.html) | [Build a byte-level tokenizer](../labs/0002-tokenizer/README.md). Add one leading space and compare the IDs and decoded bytes. | [Tokenizer comparison](../phase-2-core-concepts/CORE-LABS-RESULTS.md) |
| [Softmax and sampling](../lessons/0003-softmax-and-sampling.html) | Hold the random draw fixed. Change temperature, top-k, and top-p one at a time. | [Expected probabilities and choices](../phase-2-core-concepts/CORE-LABS-RESULTS.md) |
| [The KV cache](../lessons/0004-the-kv-cache.html) | [Build a KV cache in Python](../labs/0004-kv-cache/README.md). Compare the values returned by replay and cached execution. | [Trace and cache sizes](../phase-2-core-concepts/CORE-LABS-RESULTS.md) |
| [Prefill and decode](../lessons/0005-prefill-and-decode.html) | [Time two prompt lengths](../labs/0005-prefill-decode/README.md). Hold the generated count fixed and compare time to first token with decode time. | [Stories15M timing table](../labs/0005-prefill-decode/RESULTS.md#warm-requests) |
| [Bandwidth and quantization](../lessons/0006-bandwidth-and-quantization.html) | [Measure copy bandwidth and quantize five weights](../labs/0006-bandwidth-quantization/README.md). Change one large weight and check what happens to the smaller weights. | [Byte counts, rate estimates, and quantization error](../labs/0006-bandwidth-quantization/RESULTS.md) |

## Engines and runtime measurements

| Project | What to compare | Recorded result |
| --- | --- | --- |
| [Build the NumPy engine](../phase-3-build-numpy/STEPS.md) | Compare the full logits vector and the generated IDs with the pinned engine. | [FP32 verification results](../phase-3-build-numpy/tests/RESULTS.md) |
| [Port the engine to C](../phase-4-port-to-c/README.md) | Check FP32 parity before measuring the int8 hot loop under the same workload. | [C engine log](../LOG.md#phase-4--c-engine) |
| [Inspect a GGUF checkpoint](../phase-5-real-features/01-gguf-format.md) | Compare the tokenizer metadata, tensor types, file size, and quantization error. | [GGUF and tokenizer inspection](../phase-5-real-features/inspection.md) and [quantization comparison](../phase-5-real-features/quantization.md) |
| [Will it fit?](../lessons/capstone-will-it-fit.html) | Estimate weights, KV capacity, and working buffers. Compare the estimate with the runtime memory breakdown. | [4,096-position fit probe](../LOG.md#fit-at-4096-positions-and-the-phase-6-question) |
| [Compare MLX-LM prompt runs](../phase-5-real-features/mlx.md) | Check whether reusing an identical prompt prefix changes first-token latency. | [Reused-prefix run](../LOG.md#54--reused-prefix-mlx-lm) |
| [Investigate Vulkan offload](../phase-6-contribute/vulkan-offload.md) | Change the number of layers on the GPU and trace where the output projection runs. | [Recorded offload sweep](../phase-6-contribute/vulkan-offload.md) |

## Compare your own measurements

Record the hardware, model revision and format, command, prompt token count, output token count, and whether each run was warm. Measure several times and report the median and range. A deterministic token ID or byte count can match exactly. Timings depend on the machine and build, so first check that your experiment measures the same interval and controls the same variables.

Use the [lab log template](../LOG.md#session-template). For background on the techniques in these runs, use the [reading list](reading-list.md).
