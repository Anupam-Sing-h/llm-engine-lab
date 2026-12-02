# LLM Engine Lab

**Live site:** [anupam-sing-h.github.io/llm-engine-lab](https://anupam-sing-h.github.io/llm-engine-lab/)

**Read first, build second** — a self-paced curriculum that takes you from "I run models with Ollama/LM Studio" to "I understand what the engine does and can build one myself."

This lab exists because there is a gap between using inference engines and understanding them. The gap is crossed in two moves:

1. **Read a complete engine, line by line**, until nothing in it is mysterious.
2. **Rebuild it yourself**, first in slow-motion Python, then in C, then with the real tricks (quantization, GGUF, GPU offload).

The reference engine for reading is Andrej Karpathy's `llama2.c` — a full LLM inference engine in a single C file. It is the honest version of what LM Studio and Ollama run under the hood, with nothing hidden behind a UI.

## The teaching workspace (how this folder is organized)

This folder is both a **syllabus** and a **classroom**:

- The `phase-*` folders are the syllabus — the written curriculum with exit criteria in [ROADMAP.md](ROADMAP.md).
- `lessons/` is the classroom — short, visual, interactive HTML lessons (quizzes, simulators, calculators), one win each, guided by [MISSION.md](MISSION.md) and the teach skill's state: [GLOSSARY.md](GLOSSARY.md) (terms you've *demonstrated*), `learning-records/` (what's been learned, used to pick what's next), [RESOURCES.md](RESOURCES.md) (verified sources), [NOTES.md](NOTES.md) (how you like to be taught).
- Start with [Phase 0 · Foundations](phase-0-foundations/README.md). Use [Lesson 0001](https://anupam-sing-h.github.io/llm-engine-lab/lessons/0001-what-actually-happens-when-you-run-a-model.html) to trace the generation loop and [Follow one attention head](https://anupam-sing-h.github.io/llm-engine-lab/lessons/foundations-one-attention-head.html) to work through the attention math before studying the KV cache.
- [LOG.md](LOG.md) remains your own reflection log — separate from `learning-records/`, which the agent maintains.

## Your hardware (the constraints that teach you)

| Machine | Specs | What it teaches you |
| --- | --- | --- |
| Windows laptop | Ryzen 7 5800H, 16 GB RAM, GTX 1650 4 GB | Offloading, quantization, CPU/GPU split — the hard problems |
| Mac M2 | 16 GB unified memory | Bandwidth economics, Metal, what changes when memory is shared |

A 4 GB VRAM ceiling is a feature for this curriculum. It forces you to understand memory, which is where 90% of inference engineering actually lives.

## Structure

| Phase | Folder | Goal | Est. time |
| --- | --- | --- | --- |
| 0 — Foundations | `phase-0-foundations/` | What an LLM is, transformer anatomy, the math toolkit, environment setup | 1 week |
| 1 — Read llama2.c | `phase-1-read-llama2c/` | Guided tour of a complete engine, plus graded exercises | 1–2 weeks |
| 2 — Core concepts | `phase-2-core-concepts/` | Tokenization, KV cache, sampling, quantization, bandwidth, MoE | 2 weeks |
| 3 — Build (NumPy) | `phase-3-build-numpy/` | Rebuild the engine in pure NumPy, milestone by milestone | 1–2 weeks |
| 4 — Port to C | `phase-4-port-to-c/` | Same engine in C, benchmarked against NumPy and llama2.c | 1 week |
| 5 — Real features | `phase-5-real-features/` | GGUF format, int4 quantization, GPU offload | 2 weeks |
| 6 — Contribute | `phase-6-contribute/` | Build llama.cpp from source, land a first PR; MLX for the M2 | ongoing |

Start at `phase-0-foundations/README.md`. The full plan with exit criteria per phase is in [ROADMAP.md](ROADMAP.md).

## Rules of the lab

1. **Do not skip a phase** unless you can pass its exit criteria from memory.
2. **Verify everything on real hardware.** A concept you haven't measured (tokens/sec, cache size, quality loss) is a concept you don't own yet.
3. **Keep a log.** [LOG.md](LOG.md) is a template. After each session, write what you learned and what confused you. Confusion written down becomes tomorrow's agenda.
4. **Reference code is a last resort.** Phase 3 ships a complete reference engine (`reference/nano_engine.py`) and a stub file (`work/engine_stubs.py`). Attempt each milestone from the stub; open the reference only to compare, the way you'd check an answer key.
5. **Nothing here needs the internet after setup.** Model weights are downloaded once (a 15M-parameter model, ~60 MB) and everything runs locally.

## What you will be able to do at the end

- Explain, at the whiteboard level, every stage of a transformer forward pass and why each tensor has the shape it has.
- Predict tokens/sec from memory bandwidth before running a benchmark — and be roughly right.
- Read `llama.cpp` source without drowning, and navigate its codebase map.
- Implement and explain: KV cache, top-p sampling, int8 group quantization, a GGUF parser, layer-split GPU offload.
- Reason about MoE routing and speculative decoding (the techniques behind models like Inkling's looped MoE design) from first principles.
- Land a real contribution in `llama.cpp` or `mlx-lm`.
