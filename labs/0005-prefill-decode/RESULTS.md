# Unit 2.4 author verification

On 3 December 2026, the pinned FP32 C runner was measured on the Ryzen 7 5800H under x64 Windows, with one CPU thread, a 256-position context, and greedy sampling. The timing harness includes `run.c` from `350e04fe35433e6d2941dce5a1f53308f87058eb`. The `run.c` and `win.c` Git blob hashes matched that revision (`2fcd687a7cb637c1a3e503d3e32de336f5b7edb9` and `bb404191281df2354d6fc2b538c26092148d9103`). The model and tokenizer matched the [Assignment R sizes and SHA-256 digests](../../phase-3-build-numpy/tests/RESULTS.md#inputs-and-build). Model revision is `0bd21da7698eaf29a0d7de3992de8a46ef624add`.

## Warm requests

Each prompt ran in two fresh processes, in short–long order and then long–short order. Each process ran one first request and seven timed warm requests. The model and tokenizer stayed live within a process and each request rebuilt its KV prefix from position zero. Stdout went to a local file in every run. All 32 requests emitted eight IDs. The first generated IDs were 2501 (` upon`) and 2296 (` She`), selected after two and 37 prompt forwards, respectively. Seven decode forwards followed the first output in both cases.

| Metric | 2 prompt IDs, median (min–max) | 37 prompt IDs, median (min–max) |
| --- | ---: | ---: |
| Warm runs | 14 | 14 |
| Tokenize (ms) | 0.022 (0.018–0.031) | 2.544 (2.370–3.781) |
| Prefill (ms) | 131.727 (109.756–157.309) | 2,158.385 (2,091.759–2,955.081) |
| Request to first flush (ms) | 131.969 (109.870–157.505) | 2,161.220 (2,094.342–2,957.916) |
| First flush to last flush (ms) | 448.387 (400.174–557.317) | 407.538 (391.645–460.042) |
| Prefill rate (prompt IDs/s) | 15.188 (12.714–18.222) | 17.144 (12.521–17.688) |
| Decode rate (subsequent IDs/s) | 15.617 (12.560–17.492) | 17.176 (15.216–17.873) |

The long prompt raised warm median time to first token by about 16.4×. Decode ranges overlapped. The long prompt increased the number of keys each decode query could see, and these wall-clock runs leave the size of that extra attention cost unresolved. Python independently recomputed the seven-run summaries, checked the rate numerators and stable continuations, and pooled the raw warm rows to calculate the 14-run table.

## Model setup and first request

| Process | Open and map model (ms) | Total setup (ms) | First request to first flush (ms) | Setup start to first flush (ms) |
| --- | ---: | ---: | ---: | ---: |
| Short 1 | 0.494 | 6.302 | 195.342 | 201.644 |
| Long 1 | 0.633 | 9.161 | 2,299.030 | 2,308.193 |
| Long 2 | 0.523 | 6.227 | 2,818.468 | 2,824.695 |
| Short 2 | 0.857 | 10.465 | 214.077 | 224.542 |

Model setup includes mapping and runtime allocations. The first request also includes the tokenizer's first lookup setup and can pay for the first access to mapped weight pages. The system file cache was left in its existing state. These are first requests in new processes. Compile time, process launch, and terminal rendering are outside the timing intervals.

## Reproduce the Windows author run

Use the ordinary [CPU build instructions](README.md#build-the-instrumented-runner) when a supported compiler is available. This run used the x64 [TinyCC 0.9.27 archive](https://download.savannah.gnu.org/releases/tinycc/tcc-0.9.27-win64-bin.zip), SHA-256 `34a721949a2583fdff725312da092fa0f5f1f284b702e6f811c6954714faabb2`. The adapter compiles through `libtcc.dll` with its default C settings and without OpenMP, then enters the C `main`. It supplies FP32 math symbols from Windows `msvcrt` and a file-position adapter for the Stories15M checkpoint, which fits in the signed 32-bit `ftell` range. TinyCC printed an incompatible pointer type warning at upstream `win.c:136` and the workloads passed.

With the archive extracted and the assets set to the recorded paths, use PowerShell at the course root. `$tcc` should contain `libtcc.dll`, `include`, and `lib`.

```powershell
$python = "$HOME/anaconda3/python.exe"
$data = "$HOME/AppData/Local/Temp/llm-engine-r"
$up = "$data/llama2.c-350e04fe35433e6d2941dce5a1f53308f87058eb"
$tcc = "$HOME/AppData/Local/Temp/llm-engine-tcc-0.9.27/tcc"
$out = "$HOME/AppData/Local/Temp/llm-engine-0005-bench"
New-Item -ItemType Directory -Force -Path $out | Out-Null
$short = 'Once'
$long = 'Once upon a time, there was a little girl named Lily who lived in a small house near the forest. One day, she found a tiny blue bird in the garden.'
$common = @('--tcc-dir', $tcc, '--include', $up, '--source', 'labs/0005-prefill-decode/timing.c', '--source', "$up/win.c")
foreach ($case in @(@('short', $short), @('long', $long), @('long-2', $long), @('short-2', $short))) {
    $name, $prompt = $case
    & $python labs/0005-prefill-decode/run_with_libtcc.py @common -- "$data/stories15M.bin" "$up/tokenizer.bin" 8 7 $prompt > "$out/$name.txt" 2> "$out/$name.tsv"
    if ($LASTEXITCODE -ne 0) { throw "Timing run $name failed" }
}
```

As an input check, `256 2 Once` in place of `8 7 $prompt` returned status 1 with `Prompt IDs (2) + generated IDs (256) - 1 exceed context (256)`.

For parity with the normal CLI, compile `$up/run.c` instead of `timing.c` and pass `-- "$data/stories15M.bin" -z "$up/tokenizer.bin" -t 0 -i $short -n 9`. Then use `$long -n 44`. After the echoed prompts, the two outputs matched the exact lab continuations ` upon a time, there was a little` and ` She was so happy to see it and`.

## Boundary precheck

On 3 December 2026, on the Ryzen 7 5800H running Windows, `Get-FileHash -Algorithm SHA256` confirmed the [pinned checkpoint and tokenizer digests](../../phase-3-build-numpy/tests/RESULTS.md#inputs-and-build). The independently verified [NumPy reference](../../phase-3-build-numpy/reference/nano_engine.py) with Python 3.12.7 and NumPy 1.26.4 produced the following counts and greedy continuations for the two [lab prompts](README.md#run-the-two-cases).

| Prompt | Prompt IDs including BOS | Generated IDs | First generated ID and piece | Subsequent generated IDs | Forward calls |
| --- | ---: | ---: | --- | --- | ---: |
| Short | 2 | 8 | 2501 ` upon` | 263, 931, 29892, 727, 471, 263, 2217 | 9 |
| Long | 37 | 8 | 2296 ` She` | 471, 577, 9796, 304, 1074, 372, 322 | 44 |

The short prompt IDs were `[1, 9038]`. The long prompt IDs were `[1, 9038, 2501, 263, 931, 29892, 727, 471, 263, 2217, 7826, 4257, 365, 2354, 1058, 10600, 297, 263, 2319, 3699, 2978, 278, 13569, 29889, 3118, 2462, 29892, 1183, 1476, 263, 21577, 7254, 11199, 297, 278, 16423, 29889]`. The C timing runs reproduced both prompt counts, first generated IDs, and greedy continuations.

## Initial CPU build attempts

The WSL compile attempt returned `Wsl/E_ACCESSDENIED` before the C compiler started. The native MinGW command failed at launch with `Illegal System DLL Relocation`.

```powershell
$up = "$HOME/AppData/Local/Temp/llm-engine-r/llama2.c-350e04fe35433e6d2941dce5a1f53308f87058eb"
& 'C:/MinGW/bin/gcc.exe' -std=c11 -O2 -ffp-contract=off "-I$up" -o "$env:TEMP/llm-engine-unit-24-timing.exe" labs/0005-prefill-decode/timing.c "$up/win.c" -lm
```

The TinyCC library run above completed the CPU timing checks. The GCC/WSL, MSVC, and Apple Clang builds of the timing harness remain unmeasured.

## Lesson navigation and keyboard

Playwright drove Chrome 158.0.8127.91 at 375 px and 1100 px with current checkout files served by request routing. The course home, memory-bandwidth chapter, and Lesson 0004 reached Lesson 0005 with Tab and Enter. The short and long presets reached 9 and 44 forwards for eight generated IDs, selected first IDs 2501 and 2296, and updated their pressed state with Enter and Space. The exercise disclosure, quiz answer, quiz reset, and CPU-lab link worked with keyboard input. The timing diagram and page fit both widths without horizontal overflow or page errors.
