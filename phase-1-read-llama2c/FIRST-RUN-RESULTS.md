# Assignment A verification

## Unit 0.1 · First run

Verified on 3 December 2026 on a Ryzen 7 5800H CPU in Ubuntu 26.04 under WSL2. GCC 15.2.0 built the pinned FP32 runner in its upstream directory. I reused the source, checkpoint, and tokenizer from [Assignment R](../phase-3-build-numpy/tests/RESULTS.md#inputs-and-build).

```bash
cd "${LLAMA2C:-$HOME/src/llama2.c}"
cc -O2 -ffp-contract=off -o run run.c -lm
./run "${STORIES15M:-$HOME/models/stories15M.bin}" -z tokenizer.bin -i "Once" -n 8 -t 0
```

| Prompt | Greedy output |
| --- | --- |
| `Once` | `Once upon a time, there was a` |
| `The dog` | `The dog was very happy. He had` |

The second run changed `-i` and kept the checkpoint, tokenizer, step budget, and temperature fixed. The prompts are echoed at the start of their respective outputs. The CLI prints its own throughput to stderr. These two runs checked the command and output.

With Chromium at 375 and 1100 pixels, the course home opened Lesson 0001. Its loop controls loaded, and pressing Enter on the CPU-run link reached the first-run instructions. The browser check served the current checkout's Markdown at the link target.

The [Apple silicon first run](#apple-silicon-first-run) has its own resume commands.

To review how the runner indexes the embedding table, use the [row-major indexing exercise](../phase-0-foundations/03-math-toolkit.md#row-major-indexing). Use one small matrix in Python and C to predict an offset and check it against the values each program prints.

## Unit 0.3 · Causal attention and Phase 0 exit

The [three-token walkthrough](https://anupam-sing-h.github.io/llm-engine-lab/lessons/foundations-one-attention-head.html#causal-mask-check) was checked on 3 December 2026 with Python 3.12.7. Position 1 has raw scores `[5, 4, 7] / sqrt(2)`. After setting the last score to negative infinity, softmax returned `[0.6697615493, 0.3302384507, 0]`. The weights summed to `1.0` and the weighted head output is approximately `[3, 0.340]`. For the exit configuration with 32 vocabulary entries, width 16, four heads, and FP32, the embedding table takes 2,048 bytes and each head has width 4. Weight tying saves 512 parameters. These are author checks.

## Units 1.1–1.3 · Source tour and probe

### Prior source and reference checks

| Check | Evidence on 3 December 2026 |
| --- | --- |
| Unit 1.1 [embedding offset](02-guided-tour-of-run-c.md#unit-11--checkpoint-and-buffer-lifetimes) | Checked the mapping and cleanup against the pinned `run.c`. A Python readback of a synthetic checkpoint prefix with a 28-byte header and width 288 found `[1, 2]` at byte 1188 and `[2, 1]` at byte 2336. The C printout on Stories15M is pending. |
| Unit 1.2 [prompt boundary](02-guided-tour-of-run-c.md#unit-12--trace-the-generation-loop) | Checked the branches against pinned `generate`. Assignment R's captured `Once` run shows input 9038 at position 1 selecting 2501 (` upon`). Its fixed-ID replay shows argmax 9038 at position 0 and argmax 29892 (comma) at position 2 for IDs `[1, 3118, 2462]`, the `One day` prefix. Fresh CLI runs with the reduced step budgets are pending. |
| Unit 1.3 [trace](03-exercises.md#unit-13--capture-a-reusable-probe) | Parsed the extended C probe and ran all five existing FP32 Python regressions on Windows with NumPy 1.26.4. Assignment R checked `replay` on Stories15M. The new `trace` mode's C build, cache values, and binary readback are pending. |

### C embedding and boundary commands

Use the pinned checkout and checkpoint from the [first run](01-first-run.md#generate-the-first-story). In that checkout, build the CLI and the Unit 1.1 scratch copy with the embedding print, then run the two boundary checks against the upstream CLI.

```bash
cd "${LLAMA2C:-$HOME/src/llama2.c}"
cc --version
cc -O2 -ffp-contract=off -o run run.c -lm
cc -O2 -ffp-contract=off -o my_run my_run.c -lm
./my_run "${STORIES15M:-$HOME/models/stories15M.bin}" -z tokenizer.bin -i "Once" -n 8 -t 0
./run "${STORIES15M:-$HOME/models/stories15M.bin}" -z tokenizer.bin -i "Once" -n 1 -t 0
./run "${STORIES15M:-$HOME/models/stories15M.bin}" -z tokenizer.bin -i "Once" -n 2 -t 0
./run "${STORIES15M:-$HOME/models/stories15M.bin}" -z tokenizer.bin -i "One day" -n 2 -t 0
./run "${STORIES15M:-$HOME/models/stories15M.bin}" -z tokenizer.bin -i "One day" -n 3 -t 0
```

Record the C offset and FP32 value for both index pairs and check each value against the file. Then [build the probe](../phase-3-build-numpy/tests/README.md#build-the-c-probe) and run the [Unit 1.3 commands](03-exercises.md#unit-13--capture-a-reusable-probe). Save the TSV rows and inspect the top five IDs and scores of each final logit row. Follow the [Windows C verification](#fresh-c-verification-on-windows-cpu) to compare `trace`, `replay`, and `greedy`.

### Author verification on native Windows CPU

On 3 December 2026, native Windows Python 3.12.7 and NumPy 1.26.4 ran on the Ryzen 7 5800H. The original Assignment R assets were available locally. `Get-FileHash` matched both [pinned digests](../phase-3-build-numpy/tests/RESULTS.md#inputs-and-build). All five FP32 Python regressions passed. From the course root:

```powershell
$data = "$HOME/AppData/Local/Temp/llm-engine-r"
$model = "$data/stories15M.bin"
$tokenizer = "$data/llama2.c-350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.bin"
$python = "$HOME/anaconda3/python.exe"
Get-FileHash $model, $tokenizer
& $python -m unittest discover -s phase-3-build-numpy/tests -v
foreach ($case in @(@('Once', '1'), @('Once', '2'), @('One day', '2'), @('One day', '3'))) {
    & $python phase-3-build-numpy/reference/nano_engine.py -m $model -z $tokenizer -p $case[0] -n $case[1] -t 0 --probe
}
```

**Unit 1.1 file readback.** Python read the seven integers `(288, 768, 6, 6, 6, 32000, 256)` and found the following FP32 values. Compare these with the pending C printout.

```powershell
@'
import struct, sys
with open(sys.argv[1], 'rb') as model:
    header = struct.unpack('<7i', model.read(28))
    print(header)
    for row, column in ((1, 2), (2, 1)):
        offset = 28 + (row * header[0] + column) * 4
        model.seek(offset)
        data = model.read(4)
        print(row, column, offset, format(struct.unpack('<f', data)[0], '.9g'), data.hex())
'@ | & $python - $model
```

| Row, column | File byte | FP32 value | Bytes in file order |
| --- | ---: | ---: | --- |
| `1, 2` | 1188 | `0.00673828833` | `dcccdc3b` |
| `2, 1` | 2336 | `-0.0145626143` | `08986ebc` |

**Unit 1.2 prompt boundary.** The fresh NumPy CLI runs above produced:

| Prompt | `-n` | Text on stdout | First greedy selection |
| --- | ---: | --- | --- |
| `Once` | 1 | `Once` | None |
| `Once` | 2 | `Once upon` | Position 1, input 9038, selected 2501 (` upon`) |
| `One day` | 2 | `One day` | None |
| `One day` | 3 | `One day,` | Position 2, input 2462, selected 29892 (comma) |

**Unit 1.3 reference replay.** The independent NumPy replay below read layer 0, coordinate 0 of the key after RoPE and the value at each prompt position. It compared the `One day` rows with the same prefix of Assignment R's captured C dump.

```powershell
$env:PYTHONPATH = 'phase-3-build-numpy/reference'
$env:OPENBLAS_NUM_THREADS = '1'
@'
import sys
import numpy as np
from nano_engine import Engine, encode, load_checkpoint, load_vocab

config, weights = load_checkpoint(sys.argv[1])
vocab, btoi, scores = load_vocab(sys.argv[2], config['vocab_size'])
old_c = np.fromfile(sys.argv[3], '<f4').reshape(-1, config['vocab_size'])
for prompt in ('Once', 'One day'):
    engine = Engine(config, weights)
    ids = encode(prompt, vocab, btoi, scores)
    rows = []
    print(prompt, ids)
    for position, token in enumerate(ids):
        engine.pos = position
        logits = engine.forward(token)
        rows.append(logits)
        print(position, token, logits.argmax(), engine.kcache[0, position, 0],
              engine.vcache[0, position, 0])
    rows = np.asarray(rows, dtype='<f4')
    print(rows.nbytes, np.argsort(-rows[-1], kind='stable')[:5])
    if prompt == 'One day':
        print(np.max(np.abs(rows - old_c[:len(ids)])))
'@ | & $python - $model $tokenizer "$data/evidence/c-logits.f32"
```

| Prompt | Position | Input ID | Argmax ID | NumPy key 0 | NumPy value 0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both | 0 | 1 | 9038 | `0.00952033699` | `-0.0132495817` |
| `Once` | 1 | 9038 | 2501 | `0.146510139` | `0.074379392` |
| `One day` | 1 | 3118 | 2462 | `0.0570385903` | `0.0175445769` |
| `One day` | 2 | 2462 | 29892 | `-0.0145305535` | `-0.0202890486` |

The NumPy arrays used 256,000 and 384,000 bytes, respectively. Their final top-five IDs were `[2501, 727, 29892, 263, 297]` and `[29892, 263, 727, 297, 372]`. Across the three shared `One day` rows the maximum absolute error against the prior C capture was `2.861023e-5`, within Assignment R's `2e-4` tolerance. The fresh C trace and binary comparison are below.

**Course navigation.** Playwright drove Chrome 158.0.8127.91 at 375 and 1100 pixels. Tab reached the Unit 1.1 and 1.3 links from the home page and the Unit 1.1 link from the one-head walkthrough. Enter reached the expected Markdown URL and fragment in all six checks. Playwright routing served the current checkout and each fragment matched its target heading. Both source pages fit each width without horizontal scrolling.

### Initial CPU build attempts

`wsl.exe --exec bash -lc 'cc --version'` returned `Wsl/E_ACCESSDENIED`. `& 'C:\MinGW\bin\gcc.exe' --version` failed at process launch with `Illegal System DLL Relocation`. `Get-Command cl.exe -ErrorAction SilentlyContinue` returned no compiler. The TinyCC library completed the Windows CPU checks below. The standard [C commands](#c-embedding-and-boundary-commands) and [probe instructions](03-exercises.md#unit-13--capture-a-reusable-probe) remain available on a POSIX CPU host. After running the trace commands on that host, compare with `replay` and `greedy`:

```bash
probe="$LLAMA2C/fp32_probe"
tokenizer="$LLAMA2C/tokenizer.bin"
"$probe" "$STORIES15M" "$tokenizer" replay "$FP32_DUMPS/once-replay.f32" 1 9038
"$probe" "$STORIES15M" "$tokenizer" replay "$FP32_DUMPS/one-day-replay.f32" 1 3118 2462
cmp "$FP32_DUMPS/once.f32" "$FP32_DUMPS/once-replay.f32"
cmp "$FP32_DUMPS/one-day.f32" "$FP32_DUMPS/one-day-replay.f32"
wc -c "$FP32_DUMPS/once.f32" "$FP32_DUMPS/one-day.f32"
"$probe" "$STORIES15M" "$tokenizer" greedy 4f6e6365 2
"$probe" "$STORIES15M" "$tokenizer" greedy 4f6e6520646179 3
```

Expect successful `cmp` checks, byte counts of 256,000 and 384,000, and greedy IDs 2501 and 29892.

### Fresh C verification on Windows CPU

The 3 December 2026 run used the pinned `run.c` and `win.c` from `350e04fe35433e6d2941dce5a1f53308f87058eb`, with the checkpoint and tokenizer hashes recorded above. The native x64 TinyCC 0.9.27 library compiled the C into memory with its default flags. The [author setup](../labs/0005-prefill-decode/RESULTS.md#reproduce-the-windows-author-run) records the compiler archive hash, CRT adapter, and warning. The [original WSL run](#unit-01--first-run) remains the GCC baseline.

With the author paths `$python`, `$data`, `$up`, and `$tcc` set as in that setup, use a scratch copy of `run.c` with the [Unit 1.1 print snippet](02-guided-tour-of-run-c.md#unit-11--checkpoint-and-buffer-lifetimes) for each pair. The scratch copy in this run used a two-pair loop over `(1, 2)` and `(2, 1)`. From the course root:

```powershell
$out = "$HOME/AppData/Local/Temp/llm-engine-a-native"
$model = "$data/stories15M.bin"
$tokenizer = "$up/tokenizer.bin"
$runner = 'labs/0005-prefill-decode/run_with_libtcc.py'
$probe = 'phase-3-build-numpy/tests/fp32_probe.c'
function Invoke-AssignmentAC($source) {
    & $python $runner --tcc-dir $tcc --include $up --source $source --source "$up/win.c" -- $model @args
    if ($LASTEXITCODE -ne 0) { throw "C run failed for $source" }
}
Invoke-AssignmentAC "$out/my_run.c" -z $tokenizer -i Once -n 8 -t 0
Invoke-AssignmentAC "$up/run.c" -z $tokenizer -i Once -n 1 -t 0
Invoke-AssignmentAC "$up/run.c" -z $tokenizer -i Once -n 2 -t 0
Invoke-AssignmentAC "$up/run.c" -z $tokenizer -i 'One day' -n 2 -t 0
Invoke-AssignmentAC "$up/run.c" -z $tokenizer -i 'One day' -n 3 -t 0
Invoke-AssignmentAC $probe $tokenizer encode 4f6e6365
Invoke-AssignmentAC $probe $tokenizer trace "$out/once.f32" 1 9038
Invoke-AssignmentAC $probe $tokenizer replay "$out/once-replay.f32" 1 9038
Invoke-AssignmentAC $probe $tokenizer greedy 4f6e6365 2
Invoke-AssignmentAC $probe $tokenizer encode 4f6e6520646179
Invoke-AssignmentAC $probe $tokenizer trace "$out/one-day.f32" 1 3118 2462
Invoke-AssignmentAC $probe $tokenizer replay "$out/one-day-replay.f32" 1 3118 2462
Invoke-AssignmentAC $probe $tokenizer greedy 4f6e6520646179 3
```

- **Unit 1.1.** The C print returned `embedding byte=1188 value=0.00673828833` and `embedding byte=2336 value=-0.0145626143`. Both matched the file readback, and the scratch runner still printed `Once upon a time, there was a`.
- **Unit 1.2.** `Once` with budgets 1 and 2 printed `Once` and `Once upon`. `One day` with budgets 2 and 3 printed `One day` and `One day,`. The first generated IDs appear after the last prompt positions 1 and 2, respectively.
- **Unit 1.3.** `encode` returned `[1, 9038]` and `[1, 3118, 2462]`. Python `Path.read_bytes()` matched each `trace` file byte for byte with its `replay` file. `Once` had 256,000 bytes and `One day` had 384,000. The final-row argmax matched `greedy` for both prompts, IDs 2501 and 29892.

| Prompt | Position | Input ID | Argmax ID | C layer-0 key 0 | C layer-0 value 0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both | 0 | 1 | 9038 | `0.00952035561` | `-0.0132495426` |
| `Once` | 1 | 9038 | 2501 | `0.146510035` | `0.0743793845` |
| `One day` | 1 | 3118 | 2462 | `0.0570386872` | `0.0175446868` |
| `One day` | 2 | 2462 | 29892 | `-0.0145305376` | `-0.0202890467` |

| Final row | Top five ID and logit pairs in descending order |
| --- | --- |
| `Once` | `2501: 25.3725014`, `727: 21.4570255`, `29892: 20.0657158`, `263: 15.951685`, `297: 14.7423382` |
| `One day` | `29892: 14.1056786`, `263: 7.29811335`, `727: 7.26144409`, `297: 5.79361963`, `372: 4.85441017` |

### Apple silicon first run

Pending because Apple silicon hardware is unavailable. On that device, follow the [Apple Clang setup](../phase-0-foundations/04-environment-setup-windows.md#macos-with-apple-clang), then run:

```bash
uname -m
sw_vers
clang --version
cd "${LLAMA2C:-$HOME/src/llama2.c}"
cc -O2 -ffp-contract=off -o run run.c -lm
shasum -a 256 "${STORIES15M:-$HOME/models/stories15M.bin}" tokenizer.bin
./run "${STORIES15M:-$HOME/models/stories15M.bin}" -z tokenizer.bin -i "Once" -n 8 -t 0
```

Record the architecture, macOS and Clang versions, both artifact hashes, the continuation, and `achieved tok/s`.
