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

## Study or build the course

For the recommended order, study-hour estimates, labs, and phase exit exercises, start with the [inference engine roadmap](ROADMAP.md). It covers the first Stories15M run, NumPy and C implementations, quantization, local hardware benchmarks, modern model architectures, and a contribution project.

The [lab and results index](resources/labs-and-results.md) connects the interactive lessons to reproducible exercises and the course's measured results. Use the [inference glossary](resources/inference-glossary.md) for definitions and the [reading list](resources/reading-list.md) for topic-specific sources.

To develop the materials with 6.2 Sol, use the [assignment ledger](SOL-HANDOFF.md#assignment-ledger) to find the next unit. Record your own exercise results in [the lab log](LOG.md).

### Preview the course site

Run these commands from the repository root with Node.js 22 or later and Python 3.10 or later. On Windows, use `py` for `python3` if needed.

```sh
npm ci --prefix site
npm run build --prefix site
python3 site/check.py
python3 -m http.server 8000 --bind 127.0.0.1 --directory site/dist
```

Open [localhost:8000](http://localhost:8000/) to preview the published pages. Edit the existing Markdown to update a chapter. To publish a new chapter, add it to [the site file list](site/pages.json) and link it from a course page. The build converts links to listed Markdown into local HTML links. Code links can point to GitHub source files. The link check verifies that every generated page is reachable and that links to headings resolve.

In **Settings → Pages → Build and deployment**, use **GitHub Actions** as the source for the generated site. The [Course site workflow](.github/workflows/course-pages.yml) checks pull requests and publishes the built files from `main`. The build includes the listed Markdown, interactive lesson pages, reference HTML, and site assets. It leaves local evidence in `.proof/`.

## Rules of the lab

1. **Do not skip a phase** unless you can pass its exit criteria from memory.
2. **Verify everything on real hardware.** A concept you haven't measured (tokens/sec, cache size, quality loss) is a concept you don't own yet.
3. **Keep a log.** [LOG.md](LOG.md) is a template. After each session, write what you learned and what confused you. Confusion written down becomes tomorrow's agenda.
4. **Reference code is a last resort.** Phase 3 ships a complete reference engine (`reference/nano_engine.py`) and a stub file (`work/engine_stubs.py`). Attempt each milestone from the stub; open the reference only to compare, the way you'd check an answer key.
5. **Keep a local copy of the teaching artifacts.** The Stories15M core runs offline after setup. Later runtime comparisons and release investigations use additional downloads and upstream documentation.

## What you will be able to do at the end

- Explain, at the whiteboard level, every stage of a transformer forward pass and why each tensor has the shape it has.
- Predict tokens/sec from memory bandwidth before running a benchmark — and be roughly right.
- Read `llama.cpp` source without drowning, and navigate its codebase map.
- Implement and explain: KV cache, top-p sampling, int8 group quantization, a GGUF parser, layer-split GPU offload.
- Reason about MoE routing and speculative decoding (the techniques behind models like Inkling's looped MoE design) from first principles.
- Land a real contribution in `llama.cpp` or `mlx-lm`.
