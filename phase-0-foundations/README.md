# Phase 0 — Foundations

Four documents, read in order. Nothing here is optional: every later phase silently assumes this material. Total: one focused week.

| Doc | What it gives you |
| --- | --- |
| [01-what-an-llm-actually-is.md](01-what-an-llm-actually-is.md) | The physical truth of what a "model" is and what running one means |
| [02-transformer-anatomy.md](02-transformer-anatomy.md) | Every tensor in a Llama-style transformer. [Follow one attention head](https://anupam-sing-h.github.io/llm-engine-lab/lessons/foundations-one-attention-head.html) for the worked math and a trace through `run.c`. |
| [03-math-toolkit.md](03-math-toolkit.md) | Matrix multiplication, memory layout, numerical formats, the roofline model |
| [04-environment-setup-windows.md](04-environment-setup-windows.md) | WSL2 (or MSVC), Python+NumPy, Git, first build of `run.c` |

**Exit criteria** (from ROADMAP.md, restated): explain the byte-level journey from executing the engine binary to the first generated token; compute parameter counts by hand from a config; explain why decode is memory-bound.

Before starting, take ten minutes and write, in LOG.md, your *current* answer to: "What happens when I run a model in Ollama?" Keep it. At the end of Phase 0, rewrite it. The diff between the two answers is the phase's real deliverable.
