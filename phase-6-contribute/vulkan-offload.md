# When the vocabulary projection moves to Vulkan

SmolLM2 has 30 transformer blocks. In llama.cpp b6000, `-ngl 30` puts all 30 blocks on the GTX 1650 and leaves the vocabulary projection on the CPU. At `-ngl 31`, Vulkan also runs the final normalization and projection.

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

## Candidate documentation change

The CLI reference describes `--n-gpu-layers` as a limit on the layers to store in VRAM. A first contribution could add an example that explains why offloading all transformer blocks can still leave the output projection on the CPU. Replay the placement comparison on a current pinned revision before proposing the example. [CLI flag reference](https://github.com/ggml-org/llama.cpp/blob/master/tools/cli/README.md)

Draft wording for the example, based on b6000:

> With this 30-block SmolLM2 model, `-ngl 30` offloads every transformer block and leaves the output layer on the CPU. With `-ngl 31`, the output layer also runs on the GPU. Read the loader's offload count and output-layer message to check where the work runs.
