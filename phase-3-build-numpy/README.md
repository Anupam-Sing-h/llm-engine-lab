# Phase 3 — Build the NumPy engine

You read the engine in Phase 1. Now rebuild it — **every line from your own understanding**, in pure NumPy, where nothing is hidden and every bug is yours.

| Item | What it is |
| --- | --- |
| [STEPS.md](STEPS.md) | Milestones M0–M7, each with an acceptance test |
| [work/engine_stubs.py](work/engine_stubs.py) | Your starting point: full skeleton, every function `NotImplementedError` |
| [reference/nano_engine.py](reference/nano_engine.py) | The answer key. Open only after attempting a milestone, never before |
| [tests/README.md](tests/README.md) | The cross-check protocol against modified `run.c` (your Phase 1 E2 probe) |

## The rules

1. **Work in `work/`**, starting from the stubs. The reference is for *comparison*, not transcription. If your file starts to look like a copy of the reference, stop and rewrite from the shapes table in Phase 0 doc 02 §6.
2. **One milestone at a time.** Each has an acceptance test you run before moving on. The tests are designed so a broken milestone *cannot pass a later one*.
3. **Predict before you run.** When you test M2 (matmul), write down expected values by hand first. NumPy broadcasting and C-order reshapes are where silent bugs hide; only predictions catch them.
4. **Cross-check against the C engine at every stage**, not just the end. Your Phase 1 E2 `my_run.c` with the top-5 logits probe is the oracle.

## What "done" looks like

```bash
python3 work/engine_stubs.py -m ~/models/stories15M.bin -z ~/models/vocab.bin \
    -p "One day, a little girl named Lily" -n 200 -t 0.8
```

prints a coherent TinyStory — produced by a forward pass you wrote, a tokenizer you wrote, and a sampler you wrote — and [tests/README.md](tests/README.md) shows your logits matching the C engine with cosine similarity > 0.999.

Expect this phase to take longer than reading did. That's correct: reading was recognizing; building is recalling. The ratio of struggle to learning here is the whole point — struggle you can debug alone is what makes the knowledge load-bearing.
