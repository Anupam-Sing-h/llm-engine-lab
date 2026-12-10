# Phase 0 — Foundations

Start here if you have used a model and want to understand what the runtime does. The first three steps work in a browser, with paper for the exercises. Set aside about one focused week for this phase, including the first CPU run.

Before you begin, write a short answer to “What happens when I send a prompt to a local model?” Save it in your notes or [use the lab log template](../LOG.md#session-template). You will revisit it at the end of the phase.

## Read, predict, and run

Start with the [Lesson 0001 preview](../lessons/0001-what-actually-happens-when-you-run-a-model.html) if you haven't taken it yet.

1. **Trace the generation loop.** Read [What an LLM actually is](01-what-an-llm-actually-is.md). Identify the input to the forward pass and the point where the first new token is chosen.
2. **Follow the transformer.** Read [Transformer anatomy](02-transformer-anatomy.md), then work through [one attention head](../lessons/foundations-one-attention-head.html). Explain what the query, keys, and values each contribute.
3. **Connect a tensor to bytes in memory.** Use the [math toolkit](03-math-toolkit.md) to review vectors, dot products, and matrix dimensions. Predict an element and byte offset in the [row-major indexing exercise](03-math-toolkit.md#row-major-indexing). Compare your prediction with the [Python and C results](../labs/row-major/RESULTS.md).
4. **Generate your first story.** [Set up the CPU runner](04-environment-setup-windows.md) on Windows or macOS, then [run the Stories15M checkpoint](../phase-1-read-llama2c/01-first-run.md). The [recorded first run](../phase-1-read-llama2c/FIRST-RUN-RESULTS.md) gives you output and measurements to compare.

## Check your understanding

Rewrite your opening explanation. Name the byte-level steps from loading weights to emitting the first token. Given a small config, count the embedding parameters and compute how many bytes they occupy. Explain why reading weights can limit the speed of batch-one decode. Use the [Phase 0 exit exercise](../ROADMAP.md#phase-0--run-a-model-and-follow-one-token) for a worked check.

Use the [inference glossary](../resources/inference-glossary.md) for unfamiliar terms. For diagrams and source papers, see [foundations reading](../resources/reading-list.md#foundations-and-the-first-run).
