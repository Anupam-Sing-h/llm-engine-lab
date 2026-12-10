# Course complete — your inference portfolio

You started by asking what happens when you send a prompt to a local model. You can now answer it with bytes, shapes, and timings. This page is the end of the guided path, and the start of the evidence you keep.

## What you built

Each item below is proof that a claim in this course became something you ran.

- **A probe.** IDs, logits, and intermediate values exported from the C runner, then compared stage by stage.
- **Two engines.** A NumPy engine that matches the reference on fixed IDs and full logits, and a C port that keeps that parity while adding memory control.
- **A cache budget.** A sizing calculation for layers, KV heads, head dimension, positions, and dtype, checked against a measured allocation.
- **A bandwidth estimate.** Predicted tokens per second from weight traffic, then compared with a real decode-rate measurement.
- **A quantization check.** A Q8_0 block decoded by hand, matched against upstream, and explained in bytes per weight.
- **An offload sweep.** Prompt and generation rates at several `-ngl` settings, with the plateau or allocation failure explained from the logs.
- **A reproduction.** The Vulkan vocabulary-projection investigation, or another issue you minimized and reported.

If one of these is missing, the linked lesson is the shortest route back to it.

## The portfolio, in one table

| Artifact | Where it lives | What it proves |
| --- | --- | --- |
| First-run baseline | [Recorded first run](../phase-1-read-llama2c/FIRST-RUN-RESULTS.md) | You can run and time the reference engine. |
| Core-lab checks | [Recorded core-lab checks](../phase-2-core-concepts/CORE-LABS-RESULTS.md) | You measured tokens, cache, prefill, and quantization. |
| NumPy parity | [FP32 verification record](../phase-3-build-numpy/tests/RESULTS.md) | Your engine matches the C reference. |
| Prefill/decode sweep | [Prefill/decode results](../labs/0005-prefill-decode/RESULTS.md) | You separated prompt processing from generation. |
| Bandwidth and quantization | [Bandwidth/quantization results](../labs/0006-bandwidth-quantization/RESULTS.md) | You connected bytes per weight to measured speed. |
| Hardware verdict | [Capstone: Will it fit?](../lessons/capstone-will-it-fit.html) | You turned a spec sheet into a fit calculation. |
| Upstream investigation | [Vulkan offload case study](vulkan-offload.md) | You reproduced a real behavior and wrote it up. |

Keep the commands, artifact identity, and dates with each result. A number without those is a story, not evidence.

## The three questions to keep

When a new model or runtime appears, ask:

1. **How many bytes move per generated token?** Weights, cache, and activations. Divide by measured bandwidth for the optimistic ceiling.
2. **What does the cache cost at the context you actually use?** Layers × KV heads × head dimension × positions × bytes per element. Sharing only helps while prefixes match.
3. **Which bottleneck moved?** Quantization lowers bytes per weight; batching reuses weights across requests; speculation reduces target passes; offload trades PCIe traffic for GPU compute. Name the loop each change attacks before believing the speedup.

## Choose the next question

The course ends with a method, not a syllabus.

- **Go deeper on serving.** Read a production scheduler and trace one request through admission, paging, and continuous batching.
- **Go deeper on kernels.** Write one quantized GEMV and compare it with the upstream CUDA or Metal path.
- **Go deeper on models.** Take a new architecture, extract its config, and predict its cache and bandwidth before running it.
- **Go deeper on writing.** Turn your lab log into a reproducible issue, a benchmark table, or a documentation change.

The [contribution guide](README.md) is the on-ramp for the last one. The [reading list](../resources/reading-list.md) and [glossary](../resources/inference-glossary.md) stay useful as references.

## You are here

You can now reason from bytes and bandwidth instead of vibes. That is the durable skill: models change, but the arithmetic of memory, compute, and time does not.

If you want a single next action, open your lab log, pick the weakest artifact in the table above, and rerun it on today's hardware. Then write one paragraph explaining what changed. That paragraph is the next course.
