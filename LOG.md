# Lab log

Template for session notes. Copy the block per session. The point is not prose — it is a trail of what you actually know versus what you skimmed.

## Session template

```
## YYYY-MM-DD — session N (phase X.Y)

Did:
- <what you worked through, files/functions/concepts>

Measured:
- <numbers you produced: tokens/sec, sizes, similarity scores>

Confused about:
- <write it down even if it feels dumb; this is next session's agenda>

Exit criteria progress:
- [ ] <criterion> — can answer from memory
- [ ] <criterion> — still shaky
```

## Phase 4 · C engine

4 December 2026 · Ubuntu 26.04 under WSL2, AMD Ryzen 7 5800H, GCC 15.2.0.

### Workload

- Use the pinned Stories15M checkpoint and tokenizer from the [Phase 3 verification record](phase-3-build-numpy/tests/RESULTS.md#inputs-and-build). The local files matched both SHA-256 digests.
- Run `nano -m "$STORIES15M" -z "$LLAMA2C/tokenizer.bin" -p 'Once' -n 97 -t 0 --ids`. The prompt encodes to `[1, 9038]`. Each run takes 97 forward steps and emits 96 new IDs. Use one engine thread pinned to logical CPU 4.
- Build each release variant with `gcc -std=c11 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -o nano nano.c -lm`. Use a fresh process and empty KV cache each time. Warm the OS file cache with one discarded run per configuration. Alternate order and report the median and full range of nine runs per configuration.
- Time the generation loop with `CLOCK_MONOTONIC` in a benchmark-only copy of the CLI. Tokens/s divides the 96 emitted IDs by that interval, which includes prompt processing, sampling, and ID output. CLI wall time also includes process launch, checkpoint loading, and int8 conversion. GNU `time` reports peak RSS for the entire process.

### FP32 hot loop

The `-pg -fno-inline` profile of `412386a` attributed 1.18 of 1.20 sampled CPU seconds to `dot_product` (98.3%). `matvec` accounted for 4,836,032 of the 5,008,401 dot calls. The experiment `dee41e8` gives the FP32 matrix-vector loop eight independent partial sums and reduces them once per row.

| Stories15M FP32 | Tokens/s median [min, max] | CLI wall seconds median [min, max] | Peak RSS KiB median [min, max] |
| --- | ---: | ---: | ---: |
| Merged baseline `412386a` | 84.20 [62.15, 85.11] | 1.5245 [1.5082, 2.1310] | 65,352 [65,224, 65,356] |
| Eight accumulators `dee41e8` | 75.92 [57.95, 78.25] | 1.6754 [1.5968, 2.2118] | 65,228 [65,220, 65,356] |

The trial reduced median throughput by 9.8%. GCC reported 32-byte loop vectorization in both builds, and the separate trial profile still spent 98.0% of sampled CPU time in `matvec`. Both variants read the same weight bytes per token. The eight partial sums use 32 bytes of local FP32 state and require no added model or KV storage. The RSS ranges overlap. The experiment is on its own local branch. The int8 implementation starts from `412386a`.

All 96 workload IDs matched. The pre-existing forward checks passed the fixed prompt, grouped KV fixture, large attention scores, and full 256-position context. Across those checks, the largest absolute error was `2.10e-5` versus NumPy and `6.29e-5` versus pinned upstream C, within `2e-4`. Ordered top-five IDs and the normal CLI's greedy output also matched the references. A fixture with a 25-column projection exercised the scalar remainder and differed from the baseline by at most `8.94e-7`.

### Grouped int8 before and after

The three C configurations below ran in a separate interleaved session. Compare the rows within this table. The merged baseline and the final FP32 mode emitted the same 96 IDs.

| Engine and mode | Stories15M tokens/s median [min, max] | Stories42M tokens/s | Stories15M CLI wall seconds median [min, max] | Stories15M peak RSS KiB median [min, max] |
| --- | ---: | --- | ---: | ---: |
| `nano.c` merged FP32 `412386a` | 111.00 [109.58, 111.89] | Unmeasured | 1.1514 [1.1404, 1.1651] | 65,352 [65,224, 65,356] |
| `nano.c` final FP32 default | 110.80 [107.88, 112.09] | Unmeasured | 1.1528 [1.1434, 1.1836] | 65,352 [65,224, 65,356] |
| `nano.c --int8` | 569.26 [557.79, 588.78] | Unmeasured | 0.5593 [0.5417, 0.5677] | 114,176 [114,176, 114,176] |
| Phase 3 Python/NumPy FP32 | Unmeasured | Unmeasured | Unmeasured | Unmeasured |
| Pinned upstream `run.c` FP32 | Unmeasured | Unmeasured | Unmeasured | Unmeasured |
| Upstream `runq.c`, matching int8 export | Unmeasured | Unmeasured | Unmeasured | Unmeasured |

Grouped int8 delivered 5.14× the final FP32 generation throughput and completed the CLI workload in 49% of the FP32 time. Each group stores 32 signed bytes and a 4-byte scale. The projections and classifier read 17,086,464 packed bytes per forward pass in place of 60,751,872 FP32 bytes. Retained weight storage fell from 60,816,000 to 53,965,440 bytes, or 11.3%, because the tied embedding table stays in FP32 and the classifier gets its own packed copy. The 3,538,944-byte FP32 KV cache is the same in both modes. Int8 needs 864 bytes for activation groups. Peak RSS rose from 63.8 to 111.5 MiB because packing holds the source and destination allocations together. Both modes use the same 60,816,028-byte checkpoint on disk.

The known two-row block matched the reference outputs `1040.0` and `-5088.0` exactly. It checks signed rounding, different scales, zero and partial groups, and extreme scale products. An untied grouped-KV checkpoint with full and partial groups had a maximum logit error of `0.138082` and matched all seven argmax IDs.

| Stories15M int8 versus FP32 replay | Maximum absolute logit error | Mean absolute logit error | Minimum cosine | Argmax matches |
| --- | ---: | ---: | ---: | ---: |
| Fixed Phase 3 IDs, 416,000 logits | 0.511639 | 0.074258 | 0.99972480 | 13/13 |
| Shared FP32 benchmark prefix, 3,104,000 logits | 0.558355 | 0.069041 | 0.99958252 | 96/97 |

Both `Once` runs generated 96 IDs. At generated token 54, FP32 chose `5131` with a `0.046398` lead and int8 chose `29915` with a `0.006973` lead. A trace at that position showed the difference in the layer 0 query projection before RoPE. Both modes produced a readable story, and the int8 continuation took a different turn when Lily's mother called her inside. The fox prompt matched all 16 generated IDs. The garden prompt first differed at generated token 9 of 17 and both modes continued the story.

The speed table covers a single WSL CPU workload. NumPy and pinned upstream C served as FP32 parity references. Stories42M, the upstream quantized export, native Windows and macOS, and cold-cache or multithreaded timings remain unmeasured here.

The C port gives direct control over tensor layout, memory lifetimes, and the weight and activation formats, with a single executable that can run without NumPy. A llama.cpp-class engine also needs formats such as GGUF, lower-bit kernels, threaded execution, batched matrix multiplication for prefill, and device offload.

## Phase 5 · SmolLM2 on the Ryzen and GTX

4 December 2026. The local branch started at `e8bed6a`. The Phase 4 C sources matched PR #10 (`ca63eb3`). The WSL baseline fixture again returned `1040.0 -5088.0` and PASS. Its FP32 scales and 36-byte int8 groups differ from the 34-byte Q8_0 format below. The Stories15M generation rates above use another model and workload.

```bash
gcc -std=c11 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror phase-4-port-to-c/tests/check_int8.c -lm -o /tmp/phase5-baseline-e8bed6a-check
/tmp/phase5-baseline-e8bed6a-check
```

### 5.1 · File and tokenizer

Reused the local downloads. The BF16 source matches HuggingFaceTB revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`; both GGUFs match bartowski revision `09816acd5d99df7be770d85ea30822623dab342c`. The quantizer credits b3991. Its exact source checkout is unspecified. The b6000 Windows Vulkan archive was 22,983,105 bytes, SHA-256 `ec23abe97f35c2c2a6f59bf1c2202b447809412edbe0369b75958a786f113def`, matching the GitHub asset digest. All 37 extracted files also matched the archive contents byte for byte. The CLI reported build 6000 at `4762ad7316dcdec20016ab5985fb46a27902204d` (clang 19.1.5). [Release](https://github.com/ggml-org/llama.cpp/releases/tag/b6000)

For both GGUFs the inspector agreed with GGUFReader 0.17.1 on all 37 metadata entries and 272 tensor descriptors. Both tensor payloads start at 1,785,952 on a 32-byte boundary. The BF16 layer-zero query matrix has shape [576,576]. Its converted rows start at absolute byte 35,161,696 in Q8_0 and 34,117,984 in Q4_K_M. For the templated user turn `Hello!`, the source tokenizer and b6000 returned the same 32 IDs, including three role starts (1) and two message ends (2). [Rendered text, complete ID sequence, tensor trace and individual hashes](phase-5-real-features/inspection.md)

```powershell
$c = "$env:USERPROFILE/AppData/Local/llm-engine-lab-phase5"
$p = "$env:USERPROFILE/AppData/Local/Programs/Python/Python313/python.exe"
$lab = 'phase-5-real-features'
Get-FileHash "$c/*.gguf","$c/model.safetensors","$c/*.zip"
git hash-object "$c/config.json" "$c/tokenizer.json" "$c/tokenizer_config.json"
& "$c/b6000/llama-cli.exe" --version
$env:PYTHONPATH = "$env:USERPROFILE/AppData/Local/Temp/phase5-inspector-packages"
& $p -m pip install --target $env:PYTHONPATH gguf==0.17.1 jinja2==3.1.6 tokenizers==0.22.1
& $p "$lab/gguf_dump.py" "$c/SmolLM2-135M-Instruct-Q8_0.gguf"
& $p "$lab/check_inspection.py" $c --llama-tokenize "$c/b6000/llama-tokenize.exe"
```

### 5.2 · Q8_0 blocks and mixed quantization

The known fixture uses four 32-code blocks with signed extremes and positive, negative, subnormal and zero scales. C and b6000 reconstructed the same 128 values. Both the C dot and the b6000 CPU dot were −31.18750763. A separate FP64 sum of the upstream-decoded values gave −31.18750744. An actual 576-weight embedding row also matched elementwise. Its C dot was 3.654886484. [Fixture, tensor mix and numerical method](phase-5-real-features/quantization.md)

| SmolLM2 variant | File bytes | File bits/weight | Payload bits/weight | Weight RMSE vs BF16 | Max error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 144,811,360 | 8.612354 | 8.506138 | 0.00104454 | 0.0356445 |
| Q4_K_M | 105,454,432 | 6.271683 | 6.165467 | 0.00797823 | 0.3925781 |

Both denominators count 134,515,008 stored weights once, including the tied embedding table. The mixed file has 61 F32, 16 Q4_K, 166 Q5_0, 14 Q6_K and 15 Q8_0 tensors. It saves 27.2% on disk. In the matched CPU rows below its median decode rate was 138.24 tokens/s against 146.89 for Q8_0, with overlapping ranges.

```powershell
gcc -std=c11 -O2 -Wall -Wextra -Werror phase-5-real-features/q8_block.c -o .phase5-q8-block.exe
& $p "$lab/compare_quant.py" $c .phase5-q8-block.exe "$c/b6000/ggml-base.dll"
```

### 5.3 · One-variable sweeps

Native Windows, Ryzen 7 5800H, four prompt threads and four generation threads, GTX 1650 4 GiB, NVIDIA driver 555.97. Every fresh CLI process started with empty KV and internal warmup enabled. One discarded round per configuration warmed the file cache. Five measured rounds reversed configuration order on alternating rounds. Prompt text was `("The fox crossed the quiet river. " * 16).rstrip()`, 112 tokens. Greedy sampling emitted 32 tokens; the last prompt position supplies the first, leaving 31 timed decode steps. Context 2,048, batch and microbatch 128, seed 42, EOS ignored. CPU-only rows had zero GPU layers and GPU op offload disabled. Compare precision at zero offload or compare layer counts within Q8_0.

```powershell
& "$c/b6000/llama-cli.exe" --list-devices
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
& $p "$lab/bench_windows.py" $c
& $p "$lab/bench_windows.py" $c --check-cap
```

Each cell gives the median [minimum, maximum]. Host peak is the process working-set high-water mark read during execution. GPU peak is sampled device-wide dedicated memory in MiB at requested 50 ms intervals. It includes the desktop and can miss short peaks. Concurrent system load and clocks were uncontrolled. The run records include allocation and graph-split lines. [Main sweep](phase-5-real-features/windows-runs.jsonl) · [Separate cap sweep](phase-5-real-features/windows-cap.jsonl)

| File | Requested / actual layers | Prompt tokens/s | Decode tokens/s | Host peak MiB | GPU peak MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| Q4_K_M | 0 / 0 | 481.28 [399.43,607.97] | 138.24 [97.28,184.85] | 258.34 [258.27,258.36] | 25 [25,25] |
| Q8_0 | 0 / 0 | 523.29 [463.23,800.72] | 146.89 [98.94,168.45] | 295.82 [295.78,295.84] | 25 [25,25] |
| Q8_0 | 15 / 15 | 682.97 [619.34,1130.43] | 138.70 [68.90,160.18] | 283.48 [283.23,283.70] | 115 [115,115] |
| Q8_0 | 30 / 30 | 1672.37 [1054.43,1719.22] | 147.91 [144.90,174.88] | 261.27 [261.20,296.95] | 192 [192,192] |
| Q8_0 | 31 / 31 | 1164.54 [1068.39,1746.56] | 181.62 [170.74,211.29] | 303.79 [266.68,356.81] | 233 [233,233] |
| Cap sweep Q8_0 | 31 / 31 | 1069.30 [1024.36,1648.51] | 138.53 [133.83,167.41] | 266.59 [266.53,266.65] | 213 [213,213] |
| Cap sweep Q8_0 | 99 / 31 | 1057.88 [1029.10,1655.24] | 155.84 [135.04,172.28] | 266.57 [266.46,266.58] | 213 [213,213] |

The cap sweep shows why placement plateaus. At 31 and 99 the loader reports the same 31/31 layers (30 transformer blocks and the output layer), 136.40 MiB of Vulkan weights, 45 MiB of device KV, and two graph splits. The prompt medians differed by 1.1%. Within the main sweep, moving the output layer increased device weight allocation from 107.71 to 136.40 MiB and reduced graph splits from three to two. Median decode increased while prompt timing varied widely. The separate cap sweep also shows how far rates can move between sessions at identical placement. M2 Metal was unavailable and remains unmeasured.

### 5.4 · Reused-prefix MLX-LM

No M2 was available in this checkout's execution environment. Cold TTFT, reused-prefix TTFT, decode rate and peak unified memory are unmeasured. In the Phase 2 four-position fixture, replay and cached attention produced [2,6,4,6]. Replay projected ten K/V pairs and caching projected four. Both scored ten positions. A reused prefix similarly saves rebuilding its layer state before the first output. Later queries still attend to those positions. [KV-cache fixture](labs/0004-kv-cache/README.md)

The prepared M2 fixture uses the pinned BF16 source from 5.1 and MLX-LM 0.26.3. Convert to FP16-based affine four-bit weights in groups of 64. Keep one model loaded. The sentence from 5.3 repeated 128 times gives 896 prompt IDs under b6000. Compare a fresh cache against 512 resident prefix positions and a 384-ID suffix, with unquantized KV, 512-position prefill chunks and 32 greedy output IDs. Discard one pair and alternate order over five pairs. Measure first yielded ID and the next 31 decode intervals separately. The cache restore takes place before the timer. Zero M2 trials were possible here. [Conversion commands, cache settings and benchmark](phase-5-real-features/mlx.md)

```sh
OMP_NUM_THREADS=1 python phase-5-real-features/bench_mlx.py "$MLX_MODEL_DIR"
```

### 5.5 · Attention, routing and draft verification

All 30 SmolLM2 layers use full causal attention. Each new position adds three KV heads × 64 channels to each of K and V in every layer. With FP16 storage, 2 × 30 × 3 × 64 × 2 = 23,040 bytes per position. Moving from 2,048 to 4,096 positions adds 45 MiB for one sequence. Nine query heads share those three KV heads. All 30 layers retain growing state until the context limit.

For a separate routing example, Mixtral's config has 32 layers, eight local experts and two selected per token. Suppose one layer's router logits for expert IDs 0…7 are [0,2,0,0,3,0,0,0]. Top-two renormalization gives expert 4 a weight of 0.731059 and expert 1 a weight of 0.268941. If those experts return 10 and 2 in one output channel, the weighted channel is 7.84847. Each expert has three 4096 × 14336 projection matrices, so the layer stores 1,409,286,144 expert weights and selects 352,321,536 for that token. Attention, norms and routing add shared work. The logits and outputs are a worked fixture. [Pinned Mixtral config](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/fc7ac94680e38d7348cfa806e51218e6273104b0/config.json)

Greedy draft fixture, one round: propose IDs [11,12,13,14]. In one causal target verification pass the first three relevant greedy predictions are [11,12,99]. Accept 11 and 12, correct the third to 99 and discard the remaining proposal. Emit [11,12,99], three IDs from four proposals and two acceptances. Roll the KV state back to the accepted prefix and use 99 as the next input. With assumed 1 ms per draft step and 7 ms per batched verification, throughput is 3 / 0.011 = 273 tokens/s. A target-only step at an assumed 5 ms yields 200 tokens/s. Rejecting the first proposal would emit one token for the same 11 ms, or 91 tokens/s. These are arithmetic scenarios; model throughput is measured only in 5.3.

### 5.6 · Five physical KV pages

Ran `python phase-5-real-features/paged_kv.py`. Start with the Phase 2 shared two-position prefix A,B. Each physical page holds two positions. A request prefills at most two new positions or decodes one output per tick. S arrives at tick 1 with A,B,C and wants two outputs. L arrives at tick 2 with A,B,D,E,F,G,H and wants three. Their new tokens occupy private pages. Completed requests release references; idle pages remain available for reuse until allocation evicts one. [Runnable scheduler](phase-5-real-features/paged_kv.py)

| Tick | Owners of physical pages 0,1,2,3,4 after service | Events |
| ---: | --- | --- |
| 1 | S, free, free, free, free | S writes A,B. |
| 2 | S+L, S, L, free, free | L reuses page 0 and writes D,E. S emits S1. |
| 3 | L, idle, L, L, free | S emits S2 and releases its pages. L writes F,G. |
| 4 | L, idle, L, L, L | L writes H and emits L1. |
| 5 | L, idle, L, L, L | L caches L1 in the partially filled page and emits L2. |
| 6 | idle, idle, idle, idle, idle | Evict S's idle private page 1 for L2. L emits L3 and releases its pages. |

Counting from the start of arrival tick through the end of first output tick, TTFT is two ticks for S and three for L. The scheduler serves five output tokens. Token IDs that end a request never need another forward pass.

### Fit at 4,096 positions and the Phase 6 question

Predicted fit for Q8_0, batch one, with 136.4 MiB of device weights, 90 MiB of FP16 KV, about 25 MiB of device scratch (based on the smaller-context run), and a 512 MiB allowance for driver, display and allocation overhead. That is under 0.75 GiB of the GTX's 4 GiB. The archive on disk is separate from the 144,811,360-byte GGUF. For the CPU, budgeting the whole file resident (~138.1 MiB), 90 MiB KV, 64 MiB scratch and 512 MiB runtime gives under 0.8 GiB. Windows reported 15.4 GiB physical and 3.23 GiB available at the spot check. The measured CPU process high-water mark at the smaller context was 295.82 MiB. Memory-mapped file size alone cannot predict resident pages or process peak.

```powershell
& "$c/b6000/llama-cli.exe" -m "$c/SmolLM2-135M-Instruct-Q8_0.gguf" -p 'The fox crossed the quiet river.' -c 4096 -b 128 -ub 128 -ngl 31 -t 4 -tb 4 --no-op-offload --no-conversation --ignore-eos --seed 42 --temp 0 -n 8 --simple-io
```

The fit probe allocated 31/31 layers, 136.40 MiB of device model buffers, exactly 90 MiB of device KV and 24.28 MiB of device compute. The host mapped 28.69 MiB of model buffers and allocated 2.28 MiB of compute and 0.19 MiB of output. It generated eight tokens from seven prompt tokens with 4,096 positions reserved. These are allocator reports; driver residency and physical RAM use different counters. On a 16 GiB M2 the CPU and GPU share one physical pool. Even allowing 4 GiB for macOS and 1 GiB for runtime and buffers predicts room for this GGUF and KV. Metal residency and MLX conversion overhead remain unmeasured.

## Phase 6 · Trace the Vulkan output layer

10 December 2026. With 511 timed decode steps per run, moving from 30 to 31 offloaded layers raised median decode from 166.05 to 198.49 tokens/s. All eight measured pairs favored 31. The driver denied the clock lock, but all measured samples reported the same graphics and memory clocks for both settings. The scheduler put the tied vocabulary projection on Vulkan and reduced the split count from three to two. Time spent in the projection, copies and synchronization is still unmeasured. [Commands, raw records and draft documentation example](phase-6-contribute/vulkan-offload.md)

## Phase checklist

- [ ] Phase 0 — Foundations
- [ ] Phase 1 — Read llama2.c
- [ ] Phase 2 — Core concepts
- [ ] Phase 3 — NumPy engine
- [x] Phase 4 — C port
- [x] Phase 5 — GGUF, quantization and Ryzen/GTX offload. M2 Metal and MLX timings unmeasured.
- [ ] Phase 6 — Contribution

## Concepts owned (move a concept here only after you could explain it to someone with no notes)

- (empty — fill as you go)
