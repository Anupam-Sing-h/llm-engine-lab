# Phase 0 — Foundations

Start here if you have used a model and want to understand what the runtime does. The first three steps work in a browser, with paper for the exercises. Set aside about one focused week for this phase, including the first CPU run.

Before you begin, write a short answer to “What happens when I send a prompt to a local model?” Save it in your notes or [use the lab log template](../LOG.md#session-template). You will revisit it at the end of the phase.

## Read, predict, and run

1. **Trace the generation loop.** Read [What an LLM actually is](01-what-an-llm-actually-is.md), then step through [Lesson 0001](https://anupam-sing-h.github.io/llm-engine-lab/lessons/0001-what-actually-happens-when-you-run-a-model.html). Identify the input to the forward pass and the point where the first new token is chosen.
2. **Follow the transformer.** Read [Transformer anatomy](02-transformer-anatomy.md). Use the [math toolkit](03-math-toolkit.md) whenever you need a refresher on vectors, dot products, or matrix dimensions. Work through [one attention head](https://anupam-sing-h.github.io/llm-engine-lab/lessons/foundations-one-attention-head.html) and explain what the query, keys, and values each contribute.
3. **Connect a tensor to bytes in memory.** Predict an element and byte offset in the [row-major indexing exercise](03-math-toolkit.md#row-major-indexing). Compare your prediction with the [Python and C results](../labs/row-major/RESULTS.md).
4. **Generate your first story.** [Set up the CPU runner](04-environment-setup-windows.md) on Windows or macOS, then [run the Stories15M checkpoint](../phase-1-read-llama2c/01-first-run.md). The [recorded first run](../phase-1-read-llama2c/FIRST-RUN-RESULTS.md) gives you output and measurements to compare.

## Check your understanding

Rewrite your opening explanation. Name the byte-level steps from loading weights to emitting the first token. Given a small config, count the embedding parameters and compute how many bytes they occupy. Explain why reading weights can limit the speed of batch-one decode. Use the [Phase 0 exit exercise](../ROADMAP.md#phase-0--run-a-model-and-follow-one-token) for a worked check.

Use the [inference glossary](../resources/inference-glossary.md) for unfamiliar terms. For diagrams and source papers, see [foundations reading](../resources/reading-list.md#foundations-and-the-first-run). When you can retrace the generation loop, continue to the [guided C engine tour](../phase-1-read-llama2c/README.md).
