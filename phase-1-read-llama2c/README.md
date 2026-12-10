# Phase 1 — Read llama2.c

Read `run.c`, a complete FP32 engine in one C file. Follow checkpoint loading, tokenization, the forward pass, sampling, and generation. The upstream `runq.c` is a separate implementation for quantized checkpoints.

You built and ran the runner at the end of Foundations. This phase reads it from the outside in and adds probes. Keep the [recorded first run](FIRST-RUN-RESULTS.md) nearby as the baseline you are explaining.

| Start here | Exercise |
| --- | --- |
| [Unit 1.1 · Checkpoint and buffer lifetimes](02-guided-tour-of-run-c.md#unit-11--checkpoint-and-buffer-lifetimes) | Predict an embedding offset and print the corresponding FP32 value in C |
| [Unit 1.2 · Generation loop](02-guided-tour-of-run-c.md#unit-12--trace-the-generation-loop) | Trace two positions and find where the prompt ends and sampling starts |
| [Unit 1.3 · Logits probe and exercises](03-exercises.md#unit-13--capture-a-reusable-probe) | Export complete logits and inspect the prompt boundary. E2 and E4 carry into later phases |

## The contract

1. Read in the order given in doc 02. Don't jump to `forward` first; the structs make `forward` readable.
2. After each section, close the file and narrate the section aloud from memory. If you can't, re-read. This is slower than skimming; it is the point.
3. Exercises are not optional. Reading feels like learning; modifying code *is* learning.
4. Keep margin notes in a copy (`cp run.c my_run.c` and annotate that) — your annotated file is the phase's deliverable.

## Exit criteria

- Draw `run.c`'s call graph from memory.
- Trace one full forward pass naming every tensor and shape (use the Phase 0 doc 02 manifest).
- Explain the checkpoint format, KV cache layout, top-p sampling, and how the tokenizer merges pieces.
- All ten exercises done; `my_run.c` with the top-5 logits printout kept safe for Phase 3.
