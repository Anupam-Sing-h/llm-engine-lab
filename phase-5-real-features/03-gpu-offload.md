# 03 — GPU offload, measured

The hardware phase. llama.cpp becomes your instrument: build it, sweep `-ngl`, and *measure the cliff from Phase 2 doc 05 §3 instead of believing it*. Two machines, two lessons.

## Setup: build llama.cpp with CUDA (GTX 1650)

WSL2 (GPU passthrough works on recent Windows drivers) or native — either is fine, pick one and note which:

```bash
sudo apt install cmake build-essential
# native CUDA Toolkit from NVIDIA, or WSL CUDA:
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j
```

CPU-only build is the fallback (drop `-DGGML_CUDA=ON`) — Phase 6 uses it either way.

Sanity: `build/bin/llama-cli -m <a small Q4 GGUF from Phase 5 doc 01> -p "hello" -n 64 -no-cnv` runs.

## The experiment: the offload sweep

Get one model small enough to *fully* fit in 4 GB and one that *partially* fits (e.g. a 1B Q4 (~0.7 GB) and a 3B Q4 (~2 GB) — both had KV headroom per Phase 2 doc 02 sizing):

```bash
for NGL in 0 4 8 12 16 20 24 28 32 999; do
    ./llama-cli -m model-q4.gguf -p "<fixed 30-token prompt>" -n 128 -ngl $NGL -no-cnv 2>&1 \
        | grep "tokens per second" | sed "s/^/ngl=$NGL /"
done
```

(Your build prints generation speed at the end of each run — or add `-t` timing flags per the CLI's help; also record `--n-gpu-layers` from its logs: it *tells you* how many layers actually offloaded, which is your real x-axis.)

Then produce, for each model, the plot or table:

```
ngl:        0     4     8    12    16    999
tok/s:      ___  ___  ___  ___  ___  ___
```

## What you must be able to explain afterward

1. **The shape.** Roughly linear between ngl=0 (pure CPU: the Phase 2 doc 05 DDR4 number) and ngl=all-fits (GPU bandwidth: the 1650's number), per doc 05 §3's weighted-average law. Where it bends, and why the small model's curve is *shorter* than the big one's (fewer layers total).
2. **The cliff.** For the model that doesn't fully fit: the last few layers cost *more* per layer than the middle ones (activations crossing PCIe twice per token, plus KV/scratch placement). Find the exact layer count where returns go negative — that's the number every "will model X run on a 4 GB card?" answer actually depends on.
3. **The KV ceiling.** Push context (`-c 4096`) on the fitting model until it stops fitting. Watch *which* memory ran out. You predicted this number in Phase 2 doc 02 — now watch it be right or wrong, and record which.
4. **Prefill vs decode on GPU.** The same run prints prompt-processing speed: dozens× your CPU's, on the *same weights*, because prefill is GEMM (Phase 2 doc 05 §2) and the 1650's ~4 TFLOPs finally have something to do. One number, whole concept, measured.

## The M2 side (one evening, on the Mac)

`pip install mlx-lm`; run the same-size model there. Your deliverable isn't speed — it's the *absence of a sweep to do*: no `-ngl` exists in MLX because there's no cliff (Phase 2 doc 05 §4). Unified memory means "offload" is a no-op, and the number you get is simply `100 GB/s / bytes-per-token`, GQA and quantization permitting. Record it and reconcile it against the same formula that produced your DDR4 and 1650 numbers — three machines, one equation, all yours.

Optional stretch (only if curious): MLX's `mlx.core` exposes `mx.fast.metal_kernel`; a GEMV in Python-API Metal is a few dozen lines and runs *your* dot product on the M2's GPU. It is Phase 6's door for the Mac.

## Deliverables

1. Two sweep tables (or plots) + the bend/cliff annotations, in LOG.md.
2. The reconciliation paragraph: predicted vs measured for CPU-only, full-GPU, and M2, from `bandwidth / bytes` — with your explanation of every gap over ~30%.
3. The exit sentence: *"Offload buys the bandwidth-weighted average, the cliff sits at the layer count where PCIe crossings and KV placement outweigh VRAM speed, and prefill rides compute while decode rides bandwidth — on all three machines."*
