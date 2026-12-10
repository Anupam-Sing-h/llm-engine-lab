# Phase 6 — Contribute

Open-ended. Goal: stop being a tourist in a real engine codebase. Two tracks: **llama.cpp** (C/C++, the engine you've been circling since Phase 1) and **MLX** (the M2's home turf, smaller codebase, Python-friendly). Do the llama.cpp track's first two sections regardless of which repo you eventually touch.

The [Vulkan offload investigation](vulkan-offload.md) shows how to turn the Phase 5 measurements into a short reproduction, trace the output projection in a pinned llama.cpp build, and draft a documentation example.

## 1. Build llama.cpp from source, properly

You already built it (Phase 5 doc 03). Now do it *as a contributor*:

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build && cmake --build build --config Release -j
ctest --test-dir build        # run the test suite
```

A passing local test suite is the entry ticket to any contribution — most "why isn't my PR merged" stories end at "didn't run the tests."

## 2. Codebase map (learn to navigate before touching anything)

| Path | What lives there |
| --- | --- |
| `ggml/src/ggml-cpu/` | CPU backend: quantized matmuls (Phase 5 doc 02's real versions), SIMD, threads |
| `ggml/src/ggml-cuda/` | GPU kernels, per-quant-type dequant+GEMV/GEMM pairs |
| `ggml/src/ggml-metal/` | the Mac track |
| `ggml/src/ggml.c` + `ggml-alloc.c` | tensors, backends, memory graph (PagedAttention-adjacent alloc lives here) |
| `src/llama.cpp` | model code: GGUF loading, per-architecture forward definitions (Llama, Mistral, MoE routing — Phase 2 doc 07 in C++) |
| `src/llama-sampling.cpp` | Phase 2 doc 03's full sampler (find `min_p`, top-p's crossing entry) |
| `tools/llama-cli`, `llama-server` | the CLI you've been driving |

**Exercise:** pick any three things you met in this lab (Q8_0's dequant loop, top-p's crossing entry, the `-ngl` split logic, one MoE router) and find them in the tree. Time yourself. Under 10 minutes for three finds = you've internalized the map; write the paths in LOG.md as your index.

## 3. Pick a first contribution

Order of realism, best first:

1. **Documentation.** README clarifications, build docs for your exact environment (you now know WSL/MSVC/CUDA edge cases few docs cover). Real merges happen here weekly.
2. **Reproduce and triage an issue.** Find an open issue matching your hardware (GTX 1650 reports exist; 16 GB Macs abound). Reproduce, minimize, report findings in the thread. Engine maintainers' most稀缺 resource is *reliable reporters*; several regular contributors started exactly here.
3. **A small sampler/util patch.** Issues labeled `good first issue` are genuinely calibrated here — a missing flag, a log line, a benchmark gap. One ticket, one PR.
4. **A benchmark.** Hardware-specific performance tables (your Phase 5 sweep, formalized with `llama-bench`) are useful PRs — you already have the data and the methodology from this lab.

Working rules: read `CONTRIBUTING.md` first; match the repo's style (this is C++ with strong conventions — follow the file you're editing); small diffs; every claim in your PR should have a command you ran attached. Your lab LOG.md habit transfers directly — it's the same discipline.

## 4. The MLX track (M2)

```bash
pip install mlx-lm
git clone https://github.com/ml-explore/mlx && cd mlx
```

Much smaller than llama.cpp; Python layer (`mlx.core` ops) over Swift/Metal kernels. Your paths: `mlx/nn/layers` for forward-pass anatomy (compare each against Phase 0 doc 02 — smaller, same shapes), `mlx-lm`'s generation loop against Phase 0 doc 01 §3. The stretch goal from Phase 5 doc 03 (a `metal_kernel` GEMV) is the natural first "real" artifact here; MLX's example gallery is the on-ramp.

## 5. What "done" looks like

Use the [Vulkan offload case study](vulkan-offload.md) as a worked example, then use [Course complete](04-course-complete.md) to assemble your portfolio. Include your probe, both engines, the parity results, the hardware table, and one investigation that someone else can reproduce. You should be able to navigate the source tree and explain why your proposed change belongs there. A well-triaged issue meets the contribution goal.

One last reframe before you go: the lab started with you *asking what hardware you need*. You now know the answer is a formula, not a spec sheet — bandwidth ÷ bytes, with GQA, quant blocks, and cache sizes as the terms. When the next model drops (looped MoE or otherwise), you won't ask "what do I need to run it" — you'll compute it, and when the guides disagree with your arithmetic, you'll know which to trust.
