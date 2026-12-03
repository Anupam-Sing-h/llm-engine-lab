# Unit 2.5 — Bandwidth and one-vector quantization

Use [Lesson 0006](https://anupam-sing-h.github.io/llm-engine-lab/lessons/0006-bandwidth-and-quantization.html) in your browser to vary the context and quantize the same vector by hand. Run this lab to measure copy bandwidth on the CPU and check your arithmetic. First predict how moving from 16 to 256 visible positions changes the KV and dense byte counts. Then predict how changing one large weight affects the error on a small one.

## Run on a Windows or WSL CPU

From the repository root, use Python 3 with NumPy installed. The lab uses two 64 MiB arrays and requires no checkpoint download.

```powershell
py -3 labs/0006-bandwidth-quantization/lab.py
```

```bash
python3 labs/0006-bandwidth-quantization/lab.py
```

Use the full path to `python.exe` if your Windows launcher points to a different Python installation.

## Count the reads

1. Use the median of the nine timed `np.copyto` calls. There are two untimed warmups. Each copy counts 64 MiB of reads and 64 MiB of writes. The payload is `134,217,728` bytes per copy. `GB/s` uses decimal gigabytes. This reports an effective copy rate for this host and workload. DRAM traffic can differ with cache reuse and write allocation.
2. For Stories15M, count the six layers’ Q, K, V, and output projection matrices, their three feed-forward matrices, and the full vocabulary classifier. The classifier shares the embedding weights and reads the full table to make logits. With `d=288`, `h=768`, and `V=32,000`, this is `4 × [6 × (4d² + 3dh) + Vd] = 60,751,872` bytes. The formula omits the embedding lookup, normalization vectors, and intermediate buffers. [Pinned C forward pass](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L216-L340)
3. The model has equal query and KV head counts. For `S` visible positions, including the current position, count `6 × 2 × S × 288 × 4 = 13,824S` logical KV bytes read. Add these to the dense bytes and divide the measured effective bytes per second by the total. Compare `S=16` with `S=256` at the same bandwidth.
4. Compare the estimates with the [measured decode rates](../0005-prefill-decode/RESULTS.md#warm-requests). Name an assumption that can make the estimate optimistic. A contiguous copy uses a different access pattern and leaves out the arithmetic and other work a decode step performs. The context lengths also differ between the estimated cases and the measured runs.

## Reconstruct one int8 group

1. For `[-1, -0.5, 0.1, 0.5, 1]`, calculate `scale = max(abs(weight)) / 127`. Divide each weight by that scale and round exact halves away from zero. Multiply the resulting codes by the scale to reconstruct the weights. A zero group produces zero codes and zero reconstruction.
2. Calculate the maximum absolute error and the root mean squared error (RMSE). Count four bytes per original FP32 value and one byte per signed code plus four bytes for the shared scale in the teaching layout.
3. Change just the last weight to `8` and redo the calculation. Explain why the largest weight can still reconstruct exactly while the error at `0.1` grows. Compare your prediction with the browser widget and the terminal output.

The [author record](RESULTS.md) contains measured results and device details. Keep your own measurements and explanation in `LOG.md`.
