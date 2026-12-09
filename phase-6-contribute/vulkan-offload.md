# When the vocabulary projection moves to Vulkan

SmolLM2 has 30 transformer blocks. In llama.cpp b6000, `-ngl 30` puts all 30 blocks on the GTX 1650 and leaves the vocabulary projection on the CPU. At `-ngl 31`, Vulkan also runs the final normalization and projection.

[The b12977 follow-up](#placement-on-b12977) found that the newer build offloads the projection first.

## Reproduce the measurements

Use the [b6000 Windows Vulkan build](https://github.com/ggml-org/llama.cpp/releases/tag/b6000) at `4762ad73` and the [pinned SmolLM2-135M-Instruct Q8_0 GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q8_0.gguf). The setup matches the [Phase 5 sweep](../LOG.md#53--one-variable-sweeps), with native Windows, a Ryzen 7 5800H, a GTX 1650 4 GiB and driver 555.97.

```powershell
$cache = "$env:USERPROFILE/AppData/Local/llm-engine-lab-phase5"
$python = "$env:USERPROFILE/AppData/Local/Programs/Python/Python313/python.exe"
& $python phase-6-contribute/bench_offload.py $cache
```

Use a fresh process for each run. Hold the prompt at 112 tokens, the context at 2,048, batch and microbatch at 128, and prompt and decode threads at four. Emit 512 greedy tokens with EOS ignored. llama.cpp times 511 decode steps because the last prompt position supplies the first new token. Discard round zero and alternate order across eight measured pairs.

The driver denied `nvidia-smi -lgc 1200,1200 -i 0` because this account lacked permission to set GPU clocks. The run records contain graphics and memory clocks sampled every 100 ms as requested by the script. The samples cover startup and the workload. They are device wide and do not mark the decode interval. [NVIDIA clock lock reference](https://docs.nvidia.com/deploy/nvidia-smi/index.html#lgc-lock-gpu-clocks-min-gpu-clock-max-gpu-clock)

## Results on 10 December 2026

Rates are median [minimum, maximum] across eight measured runs per setting.

| Requested / actual layers | Prompt tokens/s | Decode tokens/s | Vulkan model / KV MiB | Graph splits |
| --- | ---: | ---: | ---: | ---: |
| 30 / 30 | 1687.28 [1651.09, 1729.62] | 166.05 [153.66, 171.07] | 107.71 / 45.00 | 3 |
| 31 / 31 | 1738.31 [1716.92, 1753.62] | 198.49 [185.74, 201.92] | 136.40 / 45.00 | 2 |

The 31-layer run decoded faster in all eight pairs. The median paired gain was 18.6%, with gains from 11.0% to 29.9%. All 18 CLI runs, including warmup, produced identical stdout hashes. All 577 GPU samples in the measured rounds reported P0, 1,740 MHz graphics and 5,000 MHz memory. Temperature ranged from 60 to 69 °C. The matching samples reduce concern about GPU clock differences at the sample points. CPU clocks and brief GPU clock changes between samples are uncontrolled. [Raw run records](windows-offload.jsonl)

## Trace the graph

Use the scheduler trace in a separate short run since debug logging changes the timing. Run these commands in PowerShell with the same `$cache`:

```powershell
$env:GGML_SCHED_DEBUG = '2'
try {
    foreach ($layers in 30,31) {
        $trace = Join-Path $env:TEMP "llm-offload-$layers.log"
        & "$cache/b6000/llama-cli.exe" -m "$cache/SmolLM2-135M-Instruct-Q8_0.gguf" `
            -p 'The fox crossed the quiet river.' -n 4 -c 2048 -b 128 -ub 128 `
            -ngl $layers -t 4 -tb 4 --no-op-offload --no-conversation --ignore-eos `
            --temp 0 --seed 42 --simple-io --verbose 2> $trace
        Select-String -Path $trace -Pattern 'layer\s+30 assigned|SPLIT #|result_output|graph splits ='
    }
} finally {
    Remove-Item Env:GGML_SCHED_DEBUG
}
```

The trace showed CPU → Vulkan → CPU at 30 layers, with `result_output` and its `token_embd.weight` operand on the CPU. At 31 layers it showed CPU → Vulkan, with both tensors on Vulkan. The scheduler trace displays the Vulkan backend as `Vulka` in the node rows.

In b6000, the loader keeps the input embedding lookup on the CPU and treats the output stage as layer index `n_layer`. The Llama loader uses the embedding weights for the projection when the GGUF has no separate `output.weight`. It can use a copy in the output buffer while the input lookup stays on the CPU. The graph builder multiplies the final normalized state by that weight to produce `result_output`. [Device assignment](https://github.com/ggml-org/llama.cpp/blob/4762ad7316dcdec20016ab5985fb46a27902204d/src/llama-model.cpp#L1718-L1745) · [Tied weights](https://github.com/ggml-org/llama.cpp/blob/4762ad7316dcdec20016ab5985fb46a27902204d/src/llama-model.cpp#L1903-L1931) · [Projection](https://github.com/ggml-org/llama.cpp/blob/4762ad7316dcdec20016ab5985fb46a27902204d/src/llama-model.cpp#L5386-L5400)

At 30 layers, the last CPU split takes the normalization input from the Vulkan split. At 31 layers, normalization and projection run in the Vulkan split, then the context reads the logits back to the host. The split count alone cannot tell us the time spent in the projection, tensor copies or synchronization. [Logit readback](https://github.com/ggml-org/llama.cpp/blob/4762ad7316dcdec20016ab5985fb46a27902204d/src/llama-context.cpp#L1019-L1029)

## Placement on b12977

The Windows Vulkan build linked from llama.cpp v1.1.1 reports build 12977 at `1579b0254`. The archive matched the published SHA-256 `7eb25d19b6279242eadcd6bca45a1ffb2660b7de7fe074014ae6e2dc739c511f`. The follow-up reused the same GTX 1650 and Q8_0 model. The `-dev Vulkan1` flag selected the GTX because this build also detected the integrated Radeon GPU. [Release](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1) · [Vulkan archive and digest](https://github.com/ggml-org/llama.cpp/releases/expanded_assets/b12977)

Run the short scheduler trace above with `llama-completion.exe` from b12977. Add `-dev Vulkan1 --fit off --flash-attn off` and change the filter to `layer\s+(0|30) assigned|offload(ed|ing)|MUL_MAT.*result_output|sched_reserve: graph:`. Check your device name first with `--list-devices`.

| Requested layers | Block 0 | Blocks 1–29 | Vocabulary projection | Graph splits | Vulkan KV MiB |
| --- | --- | --- | --- | ---: | ---: |
| 30 | CPU | Vulkan | Vulkan | 2 | 43.50 |
| 31 | Vulkan | Vulkan | Vulkan | 2 | 45.00 |

The `result_output` matrix multiply and its `token_embd.weight` operand ran on Vulkan in both traces. At 30, the CPU held 1.50 MiB of KV for block 0. A separate `-ngl all` run matched the layer assignments at 31. These runs checked placement only. The throughput table above still describes b6000.

llama.cpp now counts back from the output layer when assigning layers to the GPU. At `-ngl 30`, assignment starts at index `30 + 1 - 30 = 1`, leaving block 0 on the CPU. At `-ngl 31`, it starts at index zero. [Upstream change](https://github.com/ggml-org/llama.cpp/pull/18148) · [b12977 device assignment](https://github.com/ggml-org/llama.cpp/blob/1579b0254/src/llama-model.cpp#L1830-L1854)

## Candidate upstream changes

The CLI reference describes `--n-gpu-layers` as a limit on layers in VRAM. An example could explain that the output layer uses one slot. [Completion flag reference](https://github.com/ggml-org/llama.cpp/blob/b12977/tools/completion/README.md#common-params)

> With this 30-block SmolLM2 model, `-ngl 30` offloads the output layer and the last 29 transformer blocks. The first transformer block runs on the CPU. Use `-ngl 31` or `-ngl all` to offload all 30 transformer blocks and the output layer when the model fits.

The follow-up also found an off-by-one in the loader message. At `-ngl 31`, b12977 prints `offloading 29 repeating layers to GPU` next to `offloaded 31/31 layers to GPU`. The verbose assignments show all 30 repeating blocks on Vulkan. The reporting code caps the requested count at 30 before subtracting the output layer. A fix to that message would leave the tested placement as it is. [b12977 reporting code](https://github.com/ggml-org/llama.cpp/blob/1579b0254/src/llama-model.cpp#L2002-L2013)
