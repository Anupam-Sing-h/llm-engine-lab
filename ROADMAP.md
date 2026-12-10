# LLM inference engine roadmap

**What happens between typing a prompt and seeing the next token on your laptop?** By the end, you will have two engines you wrote, a benchmark you can repeat, and a way to decide whether a newly released model fits before downloading it.

Use this page for phase context and exit criteria. The [course map](index.html) gives the page-by-page order, and the Previous and Next controls follow it. The [course authoring guide and Sol prompts](SOL-HANDOFF.md) covers how to build or update the materials. The [mission](MISSION.md) sets the scope: local inference, engine internals, and a first open-source investigation. The examples assume comfortable Python, new C, 6–10 hours per week, a Ryzen 7 5800H laptop with 16 GB RAM and a 4 GB GTX 1650, and a 16 GB M2 Mac.

## Choose a starting point

- **First session.** Start with the [Lesson 0001 preview](lessons/0001-what-actually-happens-when-you-run-a-model.html), then open [Foundations](phase-0-foundations/README.md).
- **Already through Lesson 0004?** Try the four-position [KV-cache lab](labs/0004-kv-cache/README.md) from memory. Read [Memory bandwidth](phase-2-core-concepts/05-memory-bandwidth.md), then use [Lesson 0005](lessons/0005-prefill-and-decode.html) to compare time to first token for two prompt lengths.
- **Building the course with Sol?** Find the next authoring check in the [handoff](SOL-HANDOFF.md#assignment-ledger). The [FP32 verification record](phase-3-build-numpy/tests/RESULTS.md) gives the pinned baseline for the first run and later engine checks.

## Phase order and time budget

The tables below list the main exercises. Some unit numbers also appear in past lab records. The [course map](index.html#course-map) lists every page in order and estimates time per page. The study hours below also allow time for builds and debugging.

| Phase | What you carry into the next phase | Study hours |
| --- | --- | ---: |
| 0 · Run and trace | A repeatable first run and a tensor-shape sketch | 5–8 |
| 1 · Read the C engine | A diagram of the call path and a probe that exports reference values | 8–12 |
| 2 · Build the pieces | Small calculations for token IDs, attention, sampling, cache size, timing, and quantization error | 12–18 |
| 3 · Assemble the NumPy engine | A Stories15M generator checked against the FP32 C engine | 16–24 |
| 4 · Port and profile | A C generator, its correctness checks, and one measured optimization | 12–20 |
| 5 · Run production engines | A GGUF inspector, a quantized block implementation, hardware measurements, and a model-fit decision | 16–26 |
| 6 · Investigate and contribute | A reproducible upstream investigation and a portfolio | 6–12 |

A typical week has two short visual lessons, one longer build session, and a short return to a previous exercise. Give debugging time to the first point where expected and observed values differ. At the end of each phase, repeat the exit exercise on a changed input without the walkthrough. Record your own result in [the lab log](LOG.md). A published lesson and a completed learner exercise are separate milestones.

## The engine you are building

```mermaid
flowchart LR
    text["Prompt"] --> tok["Tokenizer"]
    tok --> ids["Prompt token IDs"]
    file["Checkpoint and config"] --> load["Loader and tensor views"]
    load --> fwd["Forward pass"]
    ids --> fwd
    fwd --> cache["Per-layer KV cache"]
    cache --> fwd
    fwd --> logits["Next-token logits"]
    logits --> sample["Sampler"]
    sample --> next["Next token ID"]
    next --> fwd
    next --> decode["Decode and emit text"]
```

In Phases 0–2, pick a value at each boundary and follow it through the C runner. In Phase 3, build each boundary in NumPy so you can compare the same value in both engines. Phase 4 changes the implementation and measures the cost. In Phase 5, the loader reads GGUF, backends choose kernels and memory placement, and the scheduler decides which requests get work. Each new feature has a point in the diagram where you can inspect its effect.

## Phase 0 · Run a model and follow one token

Use the [foundations chapters](phase-0-foundations/README.md) and the [one-head walkthrough](lessons/foundations-one-attention-head.html).

| Unit | Question | Exercise and evidence |
| --- | --- | --- |
| Preview and generation loop | Which program reads the weights? | Draw the path through the app or CLI, runtime, backend, checkpoint, and tokenizer. |
| Transformer anatomy | How does one token use earlier tokens? | Draw embeddings, normalization, queries, keys, values, causal masking, softmax, residuals, the feed-forward network, and logits. Calculate one head on a tiny prefix and predict which future position must be masked. |
| Math toolkit | What does a tensor shape tell me? | [Index one embedding row in Python and C](phase-0-foundations/03-math-toolkit.md#row-major-indexing), multiply the same matrix by a vector, and translate element counts into bytes. Explain shape, dtype, row order, and stride using the same numbers. |
| Setup and first run | Can I run the engine on my CPU? | [Build the FP32 C runner](phase-0-foundations/04-environment-setup-windows.md) and [generate a short greedy continuation](phase-1-read-llama2c/01-first-run.md). Record the command, prompt, output, toolchain, and model identity. |

**Exit exercise.** Trace one generated token from its input ID to its next-token scores. Given a second small config, calculate its embedding bytes and head dimensions. State how weight tying changes the parameter count.

## Phase 1 · Read and instrument llama2.c

Follow the [source tour and exercises](phase-1-read-llama2c/README.md). Keep a personal annotated copy of the pinned upstream source. The most useful C lesson here is reading a weight through a pointer and finding the same element in Python.

| Unit | Question | Exercise and evidence |
| --- | --- | --- |
| 1.1 | Where do the weights and temporary buffers live? | Read the config struct, header, mapped weights, scratch allocations, and cleanup. Sketch the lifetime of each. Predict a flat array offset, then print its value in C. |
| 1.2 | What runs once, once per layer, and once per token? | Trace initialization, encode, forward, sample, and decode. Mark the transition from consuming prompt IDs to selecting generated IDs. Inspect two positions. |
| 1.3 | How will I catch a plausible but wrong engine? | Complete the instrumentation exercises. Save the checkpoint identity, input IDs including BOS, position, selected layer values, and full logits for a fixed prompt. Use top-five scores for human inspection. |

**Exit exercise.** Draw the call path and rerun the probe on a second prompt. Another person should be able to tell exactly which token and position each dump describes. Reuse this probe in Phases 3 and 4.

## Phase 2 · Test the pieces before assembling them

Start each lesson with its [concept chapter](phase-2-core-concepts/README.md), then use the exercises below. Revisit the batching and MoE calculations when you interpret your Phase 5 measurements.

| Unit | Question | Exercise and evidence |
| --- | --- | --- |
| 2.1 | Why do two tokenizers split the same string differently? | Use [Lesson 0002](lessons/0002-the-tokenizer.html) and its [byte-level lab](labs/0002-tokenizer/README.md). Inspect spaces, UTF-8, merge order, byte fallback, and special IDs. Compare the teaching tokenizer with Stories15M on a fixed input. |
| 2.2 | How does a distribution become one token? | Use [Lesson 0003](lessons/0003-softmax-and-sampling.html). Compute stable softmax, temperature, greedy, top-k, and top-p on four logits. Hold the random draw fixed and identify which filter changed the result. |
| 2.3 | What work does a KV cache save? | Use [Lesson 0004](lessons/0004-the-kv-cache.html). Build one head, replay a prefix, then cache K and V. Compare outputs, projections, and score counts. Derive cache bytes from layers, KV heads, head dimension, positions, element size, and sequence count. |
| 2.4 | Why does a longer prompt delay the first token? | Use [Lesson 0005](https://anupam-sing-h.github.io/llm-engine-lab/lessons/0005-prefill-and-decode.html) and the [CPU timing lab](labs/0005-prefill-decode/README.md). Keep the generated-token count fixed and vary the prompt length. Compare model setup, prefill, time to first token, and subsequent decode. |
| 2.5 | Which bytes and operations set the speed limit? | Use [Lesson 0006](https://anupam-sing-h.github.io/llm-engine-lab/lessons/0006-bandwidth-and-quantization.html) and the [CPU bandwidth and quantization lab](labs/0006-bandwidth-quantization/README.md). Measure copy bandwidth, estimate batch-one decode at two context lengths, and quantify reconstruction error before and after changing one weight. Explain when the estimate is optimistic. |
| Batching and serving | How does the scheduler share time and memory? | In [Batching and serving](phase-2-core-concepts/06-batching.md), reuse the KV lab's prefix-sharing exercise for two requests. Simulate continuous batching, paged KV allocation, and eviction at a small token budget. Draw the schedule and page ownership. Compare first-token latency and total tokens served for a short request and a long request. |
| MoE and speculative decoding | How much work does each emitted token take? | Use [MoE and speculative decoding](phase-2-core-concepts/07-moe-and-speculative.md) to trace routing and draft verification. Read a config for grouped-query, sliding-window, or hybrid attention. Identify which layers retain growing state. Distinguish stored weights from active work. Count proposed, accepted, and emitted tokens. Explain how draft cost and acceptance affect speed. |

**Exit exercise.** Before running a new prompt, predict the effect of doubling its length on KV bytes, prefill work, and decode work per token. Explain your measurements using the runner's actual loop. A token-at-a-time teaching implementation and a batched prefill kernel do different work per invocation.

## Phase 3 · Build the FP32 NumPy engine

Use the repaired [milestones](phase-3-build-numpy/STEPS.md), [student starter](phase-3-build-numpy/work/engine_stubs.py), and [cross-check protocol](phase-3-build-numpy/tests/README.md). File format, token IDs, and model math must agree before a timing comparison means anything.

| Unit | Build in this order | Check |
| --- | --- | --- |
| 3.1 · M0–M2 | Load the legacy seven-int config and mapped tensor layout. Implement RMSNorm, SiLU, stable softmax, and a projection. | Compare dimensions, tensor offsets, and layer-zero Q for a known input ID against the C probe. |
| 3.2 · M3–M4 | Implement rotary position embeddings (RoPE), causal attention, KV updates, grouped KV-head indexing, the SwiGLU feed-forward block, residuals, and the classifier. | Feed known IDs directly. Compare a layer at positions zero and one, then all logits at a later prompt position. Use a toy configuration with fewer KV heads than query heads to exercise grouped-query attention. |
| 3.3 · M5–M6 | Read the pinned tokenizer format. Implement scored merges, byte fallback, encode/decode, sampling, stop conditions, and generation within the context limit. | Compare exact prompt IDs for leading whitespace and multibyte text. Check greedy IDs on fixed prompts and repeat a stochastic run within one implementation using a fixed seed. |
| 3.4 · M7 | Generate a story, collect a timing trace, and isolate a deliberately introduced numerical or indexing error. | Report full-vector cosine and maximum absolute error, plus the first differing stage and position. For an argmax flip, inspect the gap between the two leading scores. |

**Exit exercise.** On a held-out prompt, generate with your own engine and explain its first selected token using the reference logits. The initial target is full-vector cosine above 0.999 on the fixed FP32 example. Use the independently measured elementwise tolerance from the repaired protocol as a second check. A fluent story alone cannot identify a wrong activation function.

## Phase 4 · Port the engine to C and profile it

Use the [C port project](phase-4-port-to-c/README.md). Keep the Python engine available for comparisons.

| Unit | Build in this order | Check |
| --- | --- | --- |
| 4.1 | Port config loading, bounds checks, tensor views, allocation, and cleanup. Introduce pointer arithmetic where the first tensor needs it. | Read a known tensor element. Exercise a truncated input and the largest valid context position. |
| 4.2 | Port the FP32 forward pass, tokenizer, sampler, and CLI. | Replay the Phase 3 input IDs and full-logit checks, then generate through the normal CLI. Compare NumPy, your C port, and upstream FP32 on the same input. |
| 4.3 | Profile one hot loop. Try a single change such as loop order, compiler vectorization, or threading. Then add a simple grouped int8 matmul with explicit scales and accumulation. | Report timings, thread count, compiler flags, memory cost, and output error for each change separately. Explain a slowdown if one occurs. |

**Exit exercise.** Show one profile and a before/after table. Identify the measured bottleneck and how much error quantization introduced. The portable CPU implementation serves as the reference for the next phase.

## Phase 5 · Read real model files and compare runtimes

Start with the [production feature labs](phase-5-real-features/README.md). Use one small model for repeatable hardware experiments. Use larger or unsupported models for inspection and sizing.

| Unit | Investigation | Deliverable |
| --- | --- | --- |
| 5.1 | Read GGUF metadata, alignment, tensor names, shapes, offsets, and types. | A GGUF inspector checked against an upstream reader. |
| 5.2 | Implement Q8_0 block decoding and use it in a dot product. [Inspect the model artifacts](phase-5-real-features/inspection.md), then [verify the block](phase-5-real-features/quantization.md). | Follow the model through its config, tokenizer, chat template, tensor files, and GGUF conversion. Record source revisions, render a chat turn, and inspect its token IDs and special tokens. Inspect the tensor types in a four-bit GGUF. Compare a known block with upstream, then report file bytes, actual bits per weight, numeric error, and speed for two formats of the same model. |
| 5.3 | Run the same small GGUF with llama.cpp on Ryzen CPU, supported GTX offload, and M2 Metal. Sweep one variable at a time, including context depth or offloaded layers. | Separate prompt and generation rates, peak memory, and offloaded layers actually reported. Explain a bend, plateau, or failed allocation from the logs. Mark any unavailable backend as unmeasured. |
| 5.4 | Repeat a long shared prompt on the M2 with MLX-LM prompt caching. Connect the observed timing change to the KV lab. | Compare cold and reused-prefix time to first token and decode rate. Record model revision, conversion, quantization, and cache settings when comparing runtimes. |
| Capstone | In [Will it fit?](lessons/capstone-will-it-fit.html), select an exact Inkling 2 Mini quantized file and context. Account for shared loop weights, repeated layer applications, active experts, and optional drafter or vision components. | A fit verdict for each setup, a conditional speed estimate, and the largest uncertainty. Use a smaller runnable model to test your method if the target exceeds available memory. |

**Exit exercise.** Pick a model artifact and context length. Predict which configurations fit, budget weights, KV, scratch space, runtime and OS headroom, and compare the predictions with the available hardware. Keep disk bytes, resident RAM, dedicated VRAM, and unified memory distinct.

For Inkling, the publisher describes 24 stored decoder layers and 48 layer applications per token. That distinction makes it a useful test of any estimate based on a single parameter count. Check the selected file listing before each sizing exercise. [Publisher's model card](https://thinkingmachines.ai/model-card/inkling-2-mini/) · [GGUF artifacts](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/main)

## Phase 6 · Answer the hardware question and investigate upstream

Use the [contribution guide](phase-6-contribute/README.md) and carry forward one puzzling result from Phase 5.

| Unit | Work | Evidence |
| --- | --- | --- |
| 6.1 | Build a pinned llama.cpp or MLX-LM revision and trace the relevant loader, operator, backend, and test. | Record the revision, build commands, and test results. |
| 6.2 | Read the [Vulkan offload investigation](phase-6-contribute/vulkan-offload.md). Then investigate a documentation gap, numerical mismatch, or performance surprise. | A local issue or patch draft with the smallest reproducer, expected and observed results, environment, and relevant upstream test results. |
| 6.3 | Use [Course complete](phase-6-contribute/04-course-complete.md) to give someone the commands and evidence needed to check your conclusion. | A compact portfolio with the C probe, both engines, parity results, hardware table, model-fit decision, and investigation. A well-reproduced issue satisfies the contribution goal. |

**Exit exercise.** Pick an unfamiliar model revision and write a fit decision before downloading its weights. Name the artifact or runtime setting most likely to change the decision. Give a second reader the instructions from unit 6.2 and check whether they can reproduce the observation.

## Electives and new releases

Choose one investigation after its prerequisite. A useful result is a short comparison that changes how you read the next model card or engine release.

| After | Elective | Bounded experiment |
| --- | --- | --- |
| 2.3 | Hybrid and recurrent state | Read the Qwen3.5-0.8B layer list. Mark full-attention layers, then identify the state each remaining layer carries. [Published config](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json) |
| 3.2 | Attention kernels | Compare a small causal attention calculation with PyTorch scaled dot-product attention. Trace tiled or FlashAttention-style execution on paper and estimate intermediate memory. Record the actual backend for any timing. [PyTorch operator](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) |
| 4.3 | GPU kernel programming | Port one verified matrix-vector product to a supported CUDA or Metal backend. Include transfer and launch costs separately from kernel timing. [Backend build guidance](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) |
| 5.1 | Multimodal input | Trace an image through the processor and vision encoder to decoder input. Identify the projector artifact and the extra context or state in one supported model. [Inkling architecture](https://thinkingmachines.ai/model-card/inkling-2-mini/) |
| 5.5 | Speculative decoding methods | Compare greedy draft verification with distribution-preserving sampled verification. Count rejected proposals, correction tokens, and target passes. Read one current method and identify its additional state. [vLLM speculative decoding](https://docs.vllm.ai/en/stable/features/speculative_decoding/) |
| 5.6 | Serving at scale | Compare the toy scheduler with a documented vLLM design. Trace prefix reuse, chunked prefill, or prefill/decode disaggregation. Identify the latency or throughput trade-off and the hardware assumptions. [vLLM prefix caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/) |

For a monthly update, select one release from llama.cpp, MLX-LM, a serving engine, or a model publisher. Save the release date, revision, supported backend, claim, and one experiment. Keep the teaching baseline pinned while evaluating the new release. If it changes a core lesson, rerun that lesson's comparison before updating the [source list](RESOURCES.md). The [authoring guide](SOL-HANDOFF.md) includes the prompt for this review.
