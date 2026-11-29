# LLM Inference Engine Resources

Curated, verified sources. Knowledge for lessons is drawn from here, not from my memory. Wisdom comes from the communities at the bottom.

## Knowledge

- [Video: "[1hr Talk] Intro to Large Language Models" — Andrej Karpathy](https://www.youtube.com/watch?v=zjkBMFhNj_g)
  General-audience map of the whole territory: model as a parameters file, training, scaling. Use for: the big picture alongside Lesson 0001; his "LLM OS" framing previews where engines sit.
- [Video: "Let's build GPT: from scratch, in code, spelled out" — Andrej Karpathy](https://www.youtube.com/watch?v=kCc8FmEb1nY)
  Builds a GPT in PyTorch, every line explained. Use for: Phase 0–2 concepts (attention, forward pass). Best watched *after* the lab's own version exists in your head — then it's a review, not a spoiler.
- [Video: "Let's build the GPT Tokenizer" — Andrej Karpathy](https://www.youtube.com/watch?v=zduSFxRajkE)
  Byte-pair encoding from scratch, plus every tokenizer pathology (spacing, spelling, arithmetic). Use for: primary source for Phase 2 doc 01.
- [Repo: karpathy/llama2.c](https://github.com/karpathy/llama2.c)
  ~700 lines of C: a complete inference engine — loader, tokenizer, forward pass, sampler. Use for: the Phase 1 read-first subject and Phase 3/4 build reference. The README is itself a lesson.
- [Video series: "But what is a GPT?" and the attention chapters — 3Blue1Brown](https://www.youtube.com/watch?v=wjZofJX0v4M)
  Visual intuition for tokens, embeddings, attention. Use for: geometric intuition when a lesson's algebra doesn't click. Start with the GPT chapter; the attention chapters pair with Phase 0 doc 02.
- [Repo: ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
  The production engine this journey orbits. Use for: Phase 5–6 (GGUF, quants, offload, contribution).
- [Paper: "Attention Is All You Need" — Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)
  The original transformer. Use for: Phase 2 source-of-truth; read §3.2 after implementing attention yourself.
- [Paper: "Llama 2: Open Foundation and Fine-Tuned Models" — Touvron et al., 2023](https://arxiv.org/abs/2307.09288)
  The architecture this lab's engines run: RMSNorm, RoPE, SwiGLU, GQA. Use for: provenance of Phase 0 doc 02's design choices.

## Wisdom (Communities)

- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)
  The consumer-hardware inference community: quant releases, offload measurements, "will X run on Y" threads with real numbers. Use for: sanity-checking your bandwidth predictions against other people's measurements, and asking beginner questions safely.
- [llama.cpp GitHub Discussions](https://github.com/ggml-org/llama.cpp/discussions)
  Maintainer-adjacent Q&A. Use for: engine-specific behavior, build issues, and Phase 6 contribution prep.
- For the Mac track (Phase 5–6): the MLX community around `github.com/ml-explore/mlx` — add specifics when that phase starts.

## Gaps
- A single authoritative GGUF spec page — confirm the ggml docs path before Phase 5 doc 01.
- A high-quality MoE-for-laypeople article — we derive it from first principles (Phase 2 doc 07); a good external explainer is still worth finding.
