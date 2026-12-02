# Phase 1 — Read llama2.c

Read `run.c`, a complete FP32 engine in one C file. Follow checkpoint loading, tokenization, the forward pass, sampling, and generation. The upstream `runq.c` is a separate implementation for quantized checkpoints.

| Doc | What it is |
| --- | --- |
| [01-first-run.md](01-first-run.md) | Build, run, measure — make the engine a living thing you control |
| [02-guided-tour-of-run-c.md](02-guided-tour-of-run-c.md) | The function-by-function map, with the questions each section must answer |
| [03-exercises.md](03-exercises.md) | Ten graded modifications. Exercise 2 produces a tool you'll reuse in Phase 3 |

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
