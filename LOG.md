# Lab log

Template for session notes. Copy the block per session. The point is not prose — it is a trail of what you actually know versus what you skimmed.

## Session template

```
## YYYY-MM-DD — session N (phase X.Y)

Did:
- <what you worked through, files/functions/concepts>

Measured:
- <numbers you produced: tokens/sec, sizes, similarity scores>

Confused about:
- <write it down even if it feels dumb; this is next session's agenda>

Exit criteria progress:
- [ ] <criterion> — can answer from memory
- [ ] <criterion> — still shaky
```

## Phase 4 · C engine

4 December 2026 · Ubuntu 26.04 under WSL2, AMD Ryzen 7 5800H, GCC 15.2.0.

### Workload

- Use the pinned Stories15M checkpoint and tokenizer from the [Phase 3 verification record](phase-3-build-numpy/tests/RESULTS.md#inputs-and-build). The local files matched both SHA-256 digests.
- Run `nano -m "$STORIES15M" -z "$LLAMA2C/tokenizer.bin" -p 'Once' -n 97 -t 0 --ids`. The prompt encodes to `[1, 9038]`. Each run takes 97 forward steps and emits 96 new IDs. Use one engine thread pinned to logical CPU 4.
- Build each release variant with `gcc -std=c11 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -o nano nano.c -lm`. Use a fresh process and empty KV cache each time. Warm the OS file cache with one discarded run per configuration. Alternate order and report the median and full range of nine runs per configuration.
- Time the generation loop with `CLOCK_MONOTONIC` in a benchmark-only copy of the CLI. Tokens/s divides the 96 emitted IDs by that interval, which includes prompt processing, sampling, and ID output. CLI wall time also includes process launch, checkpoint loading, and int8 conversion. GNU `time` reports peak RSS for the entire process.

### FP32 hot loop

The `-pg -fno-inline` profile of `412386a` attributed 1.18 of 1.20 sampled CPU seconds to `dot_product` (98.3%). `matvec` accounted for 4,836,032 of the 5,008,401 dot calls. The experiment `dee41e8` gives the FP32 matrix-vector loop eight independent partial sums and reduces them once per row.

| Stories15M FP32 | Tokens/s median [min, max] | CLI wall seconds median [min, max] | Peak RSS KiB median [min, max] |
| --- | ---: | ---: | ---: |
| Merged baseline `412386a` | 84.20 [62.15, 85.11] | 1.5245 [1.5082, 2.1310] | 65,352 [65,224, 65,356] |
| Eight accumulators `dee41e8` | 75.92 [57.95, 78.25] | 1.6754 [1.5968, 2.2118] | 65,228 [65,220, 65,356] |

The trial reduced median throughput by 9.8%. GCC reported 32-byte loop vectorization in both builds, and the separate trial profile still spent 98.0% of sampled CPU time in `matvec`. Both variants read the same weight bytes per token. The eight partial sums use 32 bytes of local FP32 state and require no added model or KV storage. The RSS ranges overlap. The experiment is on its own local branch. The int8 implementation starts from `412386a`.

All 96 workload IDs matched. The pre-existing forward checks passed the fixed prompt, grouped KV fixture, large attention scores, and full 256-position context. Across those checks, the largest absolute error was `2.10e-5` versus NumPy and `6.29e-5` versus pinned upstream C, within `2e-4`. Ordered top-five IDs and the normal CLI's greedy output also matched the references. A fixture with a 25-column projection exercised the scalar remainder and differed from the baseline by at most `8.94e-7`.

### Grouped int8 before and after

The three C configurations below ran in a separate interleaved session. Compare the rows within this table. The merged baseline and the final FP32 mode emitted the same 96 IDs.

| Engine and mode | Stories15M tokens/s median [min, max] | Stories42M tokens/s | Stories15M CLI wall seconds median [min, max] | Stories15M peak RSS KiB median [min, max] |
| --- | ---: | --- | ---: | ---: |
| `nano.c` merged FP32 `412386a` | 111.00 [109.58, 111.89] | Unmeasured | 1.1514 [1.1404, 1.1651] | 65,352 [65,224, 65,356] |
| `nano.c` final FP32 default | 110.80 [107.88, 112.09] | Unmeasured | 1.1528 [1.1434, 1.1836] | 65,352 [65,224, 65,356] |
| `nano.c --int8` | 569.26 [557.79, 588.78] | Unmeasured | 0.5593 [0.5417, 0.5677] | 114,176 [114,176, 114,176] |
| Phase 3 Python/NumPy FP32 | Unmeasured | Unmeasured | Unmeasured | Unmeasured |
| Pinned upstream `run.c` FP32 | Unmeasured | Unmeasured | Unmeasured | Unmeasured |
| Upstream `runq.c`, matching int8 export | Unmeasured | Unmeasured | Unmeasured | Unmeasured |

Grouped int8 delivered 5.14× the final FP32 generation throughput and completed the CLI workload in 49% of the FP32 time. Each group stores 32 signed bytes and a 4-byte scale. The projections and classifier read 17,086,464 packed bytes per forward pass in place of 60,751,872 FP32 bytes. Retained weight storage fell from 60,816,000 to 53,965,440 bytes, or 11.3%, because the tied embedding table stays in FP32 and the classifier gets its own packed copy. The 3,538,944-byte FP32 KV cache is the same in both modes. Int8 needs 864 bytes for activation groups. Peak RSS rose from 63.8 to 111.5 MiB because packing holds the source and destination allocations together. Both modes use the same 60,816,028-byte checkpoint on disk.

The known two-row block matched the reference outputs `1040.0` and `-5088.0` exactly. It checks signed rounding, different scales, zero and partial groups, and extreme scale products. An untied grouped-KV checkpoint with full and partial groups had a maximum logit error of `0.138082` and matched all seven argmax IDs.

| Stories15M int8 versus FP32 replay | Maximum absolute logit error | Mean absolute logit error | Minimum cosine | Argmax matches |
| --- | ---: | ---: | ---: | ---: |
| Fixed Phase 3 IDs, 416,000 logits | 0.511639 | 0.074258 | 0.99972480 | 13/13 |
| Shared FP32 benchmark prefix, 3,104,000 logits | 0.558355 | 0.069041 | 0.99958252 | 96/97 |

Both `Once` runs generated 96 IDs. At generated token 54, FP32 chose `5131` with a `0.046398` lead and int8 chose `29915` with a `0.006973` lead. A trace at that position showed the difference in the layer 0 query projection before RoPE. Both modes produced a readable story, and the int8 continuation took a different turn when Lily's mother called her inside. The fox prompt matched all 16 generated IDs. The garden prompt first differed at generated token 9 of 17 and both modes continued the story.

The speed table covers a single WSL CPU workload. NumPy and pinned upstream C served as FP32 parity references. Stories42M, the upstream quantized export, native Windows and macOS, and cold-cache or multithreaded timings remain unmeasured here.

The C port gives direct control over tensor layout, memory lifetimes, and the weight and activation formats, with a single executable that can run without NumPy. A llama.cpp-class engine also needs formats such as GGUF, lower-bit kernels, threaded execution, batched matrix multiplication for prefill, and device offload.

## Phase checklist

- [ ] Phase 0 — Foundations
- [ ] Phase 1 — Read llama2.c
- [ ] Phase 2 — Core concepts
- [ ] Phase 3 — NumPy engine
- [x] Phase 4 — C port
- [ ] Phase 5 — GGUF, int4, offload
- [ ] Phase 6 — Contribution

## Concepts owned (move a concept here only after you could explain it to someone with no notes)

- (empty — fill as you go)
