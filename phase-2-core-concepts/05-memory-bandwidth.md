# 05 — Memory bandwidth: the physics of "which model fits"

Phase 0 doc 03 introduced the roofline. This doc is the field manual: every recurring question — why is CPU slow, why did offloading not help, why is the M2 fast for its RAM, why does batch size change economics — answers from one formula.

## 1. The formula and its constants

```
decode tokens/sec ≈ effective_bandwidth / bytes_read_per_token
```

Your machines' constants (memorize your two rows):

| Memory system | Peak bandwidth | Realistic effective | Notes |
| --- | --- | --- | --- |
| DDR4-3200 dual (5800H) | 51 GB/s | 25–40 GB/s | two channels × 8 bytes × 2 GT/s |
| DDR5-4800+ | 77+ GB/s | 40–60 GB/s | newer laptops |
| GTX 1650 GDDR6 | 192 GB/s | 120–160 GB/s | but only 4 GB of it |
| M2 unified | 100 GB/s | ~80–90 GB/s | shared CPU+GPU, ~11 GB usable for models |
| M2 Pro/Max | 200–400 GB/s | — | why bigger Macs scale |
| PCIe 3.0 x16 | ~16 GB/s | ~12 GB/s | the *offload* bottleneck |
| HBM (datacenter) | 1–3+ TB/s | — | why A100/H100 exist |

Sanity checks you can now do unprompted: a Q4 7B (~3.8 GB) on CPU DDR4 ≈ 8–10 tok/s *theoretical*; on the 1650 ≈ 40 tok/s *if it fit*; on M2 ≈ 25 tok/s. Your lived experience with Ollama on these machines matches — now you know why, numerically.

## 2. Decode vs prefill (the two regimes)

Work through [Lesson 0005](https://anupam-sing-h.github.io/llm-engine-lab/lessons/0005-prefill-and-decode.html), then time the pinned Stories15M engine with the [CPU lab](../labs/0005-prefill-decode/README.md).

- **Prefill** processes the prompt and writes its keys and values to the cache. The last prompt forward produces the logits that select the first generated token. The pinned C runner calls `forward` once per prompt position. Engines with batched prefill can reuse a block of weights across multiple prompt positions in a matrix multiply, raising the amount of arithmetic per byte of weight traffic.
- **Decode** feeds a generated token back into the model to produce the next one. A batch-one decode step can spend much of its time moving weights for matrix–vector products. It also reads the visible KV cache, which grows with the prompt and generated prefix. The balance between bandwidth and computation depends on the engine, hardware, and context length.

Count BOS as one of the prompt IDs. For a request with `P` prompt IDs and `G` emitted IDs, the lab measures `P` prompt forwards and `G − 1` subsequent decode forwards. It reports prompt processing, time to first token, and subsequent decode separately. Model setup includes opening and mapping the weight file. The first forward can still incur page faults as it touches the mapped weights.

## 3. The offload cliff (the diagram that explains your laptop)

A hybrid CPU+GPU engine splits layers: the first k layers' weights live in VRAM, the rest in RAM. Per token, data crosses PCIe *twice* — activations down after layer k, back up for the remainder... (in practice once each way for the residual stream):

```
        ┌─────────────────────┐
VRAM:   │ layers 0..k weights  │  ~150 GB/s inside
        └──────────┬──────────┘
                   │ activations per token: ~KB × 2 crossings
        ┌──────────┴──────────┐
PCIe:   │   ~12 GB/s shared    │  ← cliff lives here
        └──────────┬──────────┘
RAM:    │ layers k+1..N       │  ~35 GB/s inside
        └─────────────────────┘
```

Per-token time ≈ VRAM-part/bandwidth + RAM-part/bandwidth + KB-scale PCIe crossings (negligible!) — so **partial offload genuinely helps**, linearly-ish, as long as the crossings stay small (they are kilobytes, not gigabytes). The real thresholds:

- Fully in VRAM → GPU bandwidth throughout.
- Doesn't fit at all → you save nothing by putting *some* layers in VRAM if you also keep *most* in RAM... actually you do save proportionally — the common misconception is the reverse: people expect offload to "unlock GPU speed" and instead get the weighted average. Offload buys you the **mixture**, never the maximum.
- The crossing is cheap only because activations are small. With KV cache in the *wrong* half, or expert-routing traffic in MoE (doc 07), crossings grow and the cliff steepens.

## 4. Why the M2 punches above its weight

Same formula, different constant: unified memory means no PCIe cliff — CPU and GPU read the same 100 GB/s pool, so "offload" is free and the whole model runs at one bandwidth. Costs: 100 GB/s is far below a discrete GPU's, so an M2 beats a 1650 *only when the 1650 can't fit the model*. For models that *do* fit in 4 GB, discrete wins (192 vs 100). This single comparison explains the entire laptop-vs-Mac decision you made in choosing what to run where — and it's all one formula.

## 5. Measure-it drills

**Drill 1 — Estimate batch-one decode.** Use [Lesson 0006](https://anupam-sing-h.github.io/llm-engine-lab/lessons/0006-bandwidth-and-quantization.html) and the [CPU lab](../labs/0006-bandwidth-quantization/README.md) to measure copy bandwidth and count dense matrix and KV reads. Hold the bandwidth fixed while changing the visible context from 16 to 256 positions. Compare the estimate with the measured decode rates from Unit 2.4 and explain what the copy workload leaves out.

**Drill 2 — Predict the cost of a longer prompt.** Use the [CPU lab](../labs/0005-prefill-decode/README.md) to compare two prompt lengths with the same emitted-token count. Predict changes in prefill time, time to first token, and time per subsequent token. Record the medians, ranges, and run counts. Use the visible cache prefix and the pinned runner's single-position `forward` calls to explain what you observe.

**Drill 3 — size-ladder planning.** You already computed the 7B ladder in doc 04 Drill 3. Extend it: for each rung, predict tok/s on DDR4, on the 1650 (fitting cases), on M2. This is the table you'll re-verify empirically in Phase 5 doc 03 with the offload sweep — keep it; comparing predicted vs measured is the drill.

For the exit exercise, identify one workload where weight traffic dominates and one factor that could invalidate your bandwidth estimate. Explain how batching prompt positions changes weight reuse and how a longer prefix changes the KV traffic during decode.
