# Curated reading list

Short on purpose. Each item earns its slot; each has a *when* — matched to the phase where it pays off. Read nothing here early: primary sources hit differently once the lab's own version is already in your head.

## Watch/read during Phase 0–1

| Item | Why |
| --- | --- |
| **Karpathy — "Let's build GPT: from scratch, in code, spelled out"** (YouTube) | The forward pass of this lab, built live. Watch *after* Phase 0 doc 02 so it's a review, not a preview. |
| **Karpathy — "Let's build the GPT Tokenizer"** (YouTube) | Phase 2 doc 01 as a masterclass. The pending-buffer, merges-as-priorities, and special-token security all appear. |
| **karpathy/llama2.c repo README** | The author's own map of the file you read. His tone about "fake BPE" and educational scope is the right calibration for your Phase 3. |
| **"Attention Is All You Need"** (Vaswani et al., 2017) | The original. Read §3.2 only on first pass — you've already implemented everything in it by then; the paper becomes a checklist. |

## Phase 2 sources (primary, not secondary)

| Item | Covers |
| --- | --- |
| **Llama 1 & 2 papers** (Touvron et al., 2023) | RMSNorm, SwiGLU, RoPE choices; Llama 2's GQA adoption. Your Phase 0 doc 02 with provenance. |
| **GQA paper** (Ainslie et al., 2023) | The KV-cache economics behind `n_kv_heads` (doc 02). |
| **Mixtral paper** (2024) | MoE routing as shipped in a real model (doc 07). |
| **Leviathan et al., "Fast Inference via Speculative Decoding"** (2023) | The no-quality-loss proof you'll want to check against doc 07's claims. |
| **vLLM / PagedAttention paper** (Kwon et al., SOSP 2023) | Doc 06's memory-systems trick, from its authors. |
| **FlashAttention** (Dao et al., 2022) | Doc 02 §4's kernel trick. Skim the tiling diagrams; the intro section alone is worth it. |
| **LLM.int8()** (Dettmers) and **GPTQ/AWQ papers** | Where the outlier story (doc 04 §2) was discovered, and what calibration-based quant adds. |
| **llama.cpp repo: quant discussions in early PRs** | The Q-zoo's design notes — read like lab notebooks, exactly the "why groups, why super-blocks" reasoning of doc 04. |
| **GGUF spec** (`ggml-org/ggml` docs) | Phase 5 doc 01's ground truth. Keep open while building the dumper. |
| **Karpathy — llama2.c companion video** (his "Intro to LLMs"/llama2.c walkthrough) | Best consumed *after* your own guided tour, to compare mental models. |

## Phase 5–6 and beyond

| Item | Covers |
| --- | --- |
| **DeepSeek-V2/V3 technical reports** | Modern MoE + attention design at scale; the lineage of "26B total / 5.4B active" architectures. Dense but skimmable at the architecture sections. |
| **ik_llama.cpp repo discussions** (Iwan Kawrakow) | CPU/hybrid quantization pushed hard — the performance-per-watt frontier your DDR4 numbers live on. |
| **ExLlamaV3** (turboderp) | The other engine philosophy: GPU-only, EXL quants. Contrast with llama.cpp's portability-first design. |
| **ml-explore/mlx + mlx-lm repos** | The Mac track (Phase 6 §4). Start with `mlx/nn/layers`, compare shapes against Phase 0 doc 02. |
| **Karpathy — llama2.c "the sequel": nanoGPT + nanoGPT speedruns** | If the *training* side ever starts calling, that's the door — separate hobby, same house. |

## The rule for all of it

Primary sources only, and only at their matched phase. A paper read before you've implemented its mechanism reads like homework; the same paper after reads like gossip — "oh, *that's* why everyone copies the 0.044715 constant." If a link has rotted by the time you get there, the title + author still finds it; nothing in this list depends on a URL surviving.
