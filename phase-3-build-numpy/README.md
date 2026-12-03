# Phase 3 — Build the NumPy engine

You read the engine in Phase 1. Now rebuild it — **every line from your own understanding**, in pure NumPy, where nothing is hidden and every bug is yours.

| Item | What it is |
| --- | --- |
| [STEPS.md](STEPS.md) | Milestones M0–M7, each with an acceptance test |
| [work/engine_stubs.py](work/engine_stubs.py) | Your starting point: full skeleton, every function `NotImplementedError` |
| [reference/nano_engine.py](reference/nano_engine.py) | The answer key. Open only after attempting a milestone, never before |
| [tests/README.md](tests/README.md) | The full-logit and token-ID checks against pinned upstream `run.c` |

## The rules

1. **Work in `work/`**, starting from the stubs. The reference is for *comparison*, not transcription. If your file starts to look like a copy of the reference, stop and rewrite from the shapes table in Phase 0 doc 02 §6.
2. **One milestone at a time.** Each has an acceptance test you run before moving on. The tests are designed so a broken milestone *cannot pass a later one*.
3. **Predict before you run.** When you test M2 (matmul), write down expected values by hand first. NumPy broadcasting and C-order reshapes are where silent bugs hide; only predictions catch them.
4. **Cross-check against the C engine at every stage**, not just the end. Use your Phase 1 E2 probe to inspect a stage. Use the upstream probe in the cross-check protocol for full logits.

## What "done" looks like

From `phase-3-build-numpy/`, with the paths from the Phase 0 setup, run the starter after completing M0–M6.

```bash
python3 work/engine_stubs.py -m ~/models/stories15M.bin -z ~/src/llama2.c/tokenizer.bin \
    -p "One day, a little girl named Lily" -n 200 -t 0.8
```

Your engine prints a story. Record the full-logit and greedy-ID comparisons using the [cross-check protocol](tests/README.md).

Expect this phase to take longer than reading did. That's correct: reading was recognizing; building is recalling. The ratio of struggle to learning here is the whole point — struggle you can debug alone is what makes the knowledge load-bearing.
