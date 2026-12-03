# Phase 4 — Port to C

Same engine, new language. Goals: prove your understanding transfers to the metal, get a benchmark table you produced yourself, and implement grouped int8 multiplication after verifying your FP32 port.

## The plan

**Target:** `nano.c` — a single C file, your NumPy engine's twin. fp32 first (honesty), then int8 (speed).

Port in this order; each step compiles and runs before the next:

1. **M1 — Loader.** Read the legacy FP32 header and load the tensors into one allocation. Check the config, tensor offsets, and classifier tying against Phase 3 Check A.
2. **M2 — Elementwise helpers.** `rmsnorm`, `softmax`, `silu` — pure float loops. Any C textbook refresh needed, do it now, not later.
3. **M3 — Forward.** Port layer by layer. Keep the *exact* buffer structure of your Python engine (`x`, `xb`, `q`, caches, ...). Indexing by hand (`wq[l]` at stride `dim*dim`) is the whole difficulty; be systematic: `W[l][i][j]` = `wq + l*dim*dim + i*dim + j`.
4. **M4 — Generate loop, greedy first.** Same prompt as Phase 3's Check C.
5. **M5 — Tokenizer + sampler.** Scored adjacent merges with byte fallback, followed by temperature and top-p sampling.
6. **M6 — CLI.** Mirror your Python flags so both engines take identical commands.

## Build

WSL:
```bash
gcc -O2 -o nano nano.c -lm        # then later: -O3 -march=native, measure both
```
Native MSVC: `cl /std:c11 /O2 nano.c`.

## Unit 4.1. Check the FP32 checkpoint loader

Build `nano.c` from this directory. With NumPy installed, run the loader and compare its output with Phase 3. Use the checkpoint from the [Phase 0 setup](../phase-0-foundations/04-environment-setup-windows.md).

```bash
./nano "$HOME/models/stories15M.bin"
python3 tests/verify_loader.py ./nano --model "$HOME/models/stories15M.bin"
```

On Windows, use `./nano.exe` and `py -3` from PowerShell with the path to your checkpoint.

Expect `header_bytes 28`, `config 288 768 6 6 6 32000 256`, and `classifier tied`. Each tensor row gives its byte offset, float count, and the first and last FP32 bit patterns in hexadecimal. `emb` and `wcls` both start at byte 28 in Stories15M. The last two stored tensors hold the legacy RoPE tables.

The regression check compares all tensor rows with the NumPy reference. It also uses small tied and untied checkpoints with grouped KV heads and checks that the loader rejects truncated headers, truncated payloads, trailing bytes, and invalid dimensions. Omit `--model` to run just the small fixtures.

## Acceptance

1. **Check FP32 parity.** Replay the fixed IDs through your C port and compare all logits with your NumPy engine and pinned upstream C. Compare the greedy ID streams on the same prompts. For an argmax difference, record the first changed token, the leading logit gap, and the first differing stage. [Phase 3 protocol](../phase-3-build-numpy/tests/README.md)
2. **The benchmark table** (fill with measurements, explain each row in one sentence):

```
| engine                        | quant | tok/s (15M) | tok/s (42M) | notes |
| ------------------------------ | ----- | ----------- | ----------- | ----- |
| Python/NumPy (Phase 3)        | fp32  |             |             |
| nano.c                        | fp32  |             |             |
| nano.c                        | int8  |             |             |
| run.c (llama2.c)              | fp32  |             |             |
| runq.c (matching export)      | int8  |             |             |
```

3. **int8 yourself.** Reimplement group quantization (GS=32, per-group scale, integer accumulator. See Phase 1 doc 02) *from your understanding of why*, not by copying: your Phase 2 doc 04 notes should suffice. Verify: outputs remain coherent (spot-check 3 prompts), speed changes by the factor you predicted in Phase 2 doc 04 Drill 1.

## What the numbers will teach you

- **NumPy vs C-fp32:** closer than intuition says. Dot products are memory-bound; NumPy calls optimized BLAS-ish loops, your C code calls the compiler's auto-vectorizer. If your C beats NumPy by only ~2–3×, that's *correct physics*, not a failure — the bandwidth wall equalizes languages.
- **C-fp32 → C-int8:** your measured ratio (expect ~1.5–3×) versus the naive 4× traffic cut — the gap is the fp32 embedding read + cache traffic that didn't shrink. This is Phase 2 doc 04 Drill 1's answer, now in your own table.
- **You vs run.c:** if run.c wins, find out why (loop structure, restrict, SIMD friendliness). Reading the assembly diff (`objdump -d` or compiler explorer) is optional gold; even without it, list three structural differences.

## Deliverable

`nano.c`, the LOG.md table with explanations, and a paragraph answering: *"What does the C port give me that the NumPy engine didn't — and what does it still lack before it's llama.cpp?"* (Answers you should reach: memory control and portability; it lacks threading, GEMM prefill, GGUF, int4, offload — the Phase 5 syllabus.)
