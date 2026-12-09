# Unit 2.4 · Time prompt processing and token generation

Predict what happens to time to first token when the prompt grows from 2 IDs to 37 IDs and the output stays at 8 IDs. Then predict whether the seven later tokens will each take the same time at both context depths. Write down your predictions before running the CPU lab for [Lesson 0005](https://anupam-sing-h.github.io/llm-engine-lab/lessons/0005-prefill-and-decode.html).

If this is your first terminal exercise, [get the course files](../../resources/labs-and-results.md#get-the-course-files) before building the runner.

## Build the instrumented runner

Use the [CPU setup](../../phase-0-foundations/04-environment-setup-windows.md#build-and-download-in-wsl-or-macos) to get the `350e04fe35433e6d2941dce5a1f53308f87058eb` checkout and its tokenizer, plus `stories15M.bin` from model revision `0bd21da7698eaf29a0d7de3992de8a46ef624add`. Compare the artifact hashes with the [FP32 verification record](../../phase-3-build-numpy/tests/RESULTS.md#inputs-and-build). [`timing.c`](timing.c) includes the pinned `run.c` with its CLI disabled and calls its transformer, encoder, sampler, and output functions. The lab loop emits the continuation and leaves prompt echo out of the measurements.

From the course repository root in WSL or macOS Terminal:

```bash
LLAMA2C="${LLAMA2C:-$HOME/src/llama2.c}"
STORIES15M="${STORIES15M:-$HOME/models/stories15M.bin}"
LAB_OUT="${LAB_OUT:-$HOME/models/stories15m-timing}"
mkdir -p "$LAB_OUT"
git -C "$LLAMA2C" rev-parse HEAD
cc -std=c11 -O2 -ffp-contract=off -I"$LLAMA2C" \
  -o "$LAB_OUT/timing" labs/0005-prefill-decode/timing.c -lm
```

The build uses FP32, CPU, one thread without OpenMP, and the model's 256-position context. For a native Windows build, use Developer PowerShell with `cl /std:c11 /O2 /fp:precise "/I$llama2c" "/Fo$labOut/" "/Fe$labOut/timing.exe" labs/0005-prefill-decode/timing.c "$llama2c/win.c"` after assigning the same paths to `$llama2c` and `$labOut` and creating the output directory.

## Run the two cases

The positional arguments after the model and tokenizer are output ID count, warm repeat count, and prompt. Each command streams the continuation on stdout and writes its timing report on stderr. Use the same stdout destination for both cases.

```bash
long_prompt='Once upon a time, there was a little girl named Lily who lived in a small house near the forest. One day, she found a tiny blue bird in the garden.'
"$LAB_OUT/timing" "$STORIES15M" "$LLAMA2C/tokenizer.bin" 8 7 'Once' 2> "$LAB_OUT/short.tsv"
"$LAB_OUT/timing" "$STORIES15M" "$LLAMA2C/tokenizer.bin" 8 7 "$long_prompt" 2> "$LAB_OUT/long.tsv"
cat "$LAB_OUT/short.tsv" "$LAB_OUT/long.tsv"
```

Read `prompt_ids`, `generated_ids`, and `first_id` in each raw row. Expect `2, 8, 2501` for the short prompt, and `37, 8, 2296` for the long one. One row is the first request and seven are warm requests for each prompt. The summary reports the median and spread (minimum through maximum) over the warm requests, with the sample count in `warm_runs`. Rates are computed per request and then summarized.

## Count the work

The Stories15M tokenizer encodes the prompt with a beginning-of-sequence ID (BOS). `P` is the resulting ID count including BOS. `G` counts the selected IDs whose pieces reach the output. The pinned runner's BOS stop ID is excluded. The lab also stops with an error if the upstream output filter would suppress a generated piece. That keeps the compared requests at exactly `G` outputs.

| Region | Input positions | Forward calls | Generated IDs emitted |
| --- | --- | ---: | ---: |
| Prompt processing, or prefill | `0` through `P - 1` | `P` | The final logits supply the first ID |
| Generation after first output, or decode | `P` through `P + G - 2` | `G - 1` | `G - 1` |

The first generated ID is selected from the logits at position `P - 1`, converted to its text piece, and flushed before the decode timer starts. The first ID is fed back at position `P` to select the second. The context must fit `P + G - 1` forward calls. Upstream `-n` measures that forward budget. For this lab's short and long prompts, the equivalent CLI budgets are `9` and `44`.

| Report field | Timer starts | Timer ends |
| --- | --- | --- |
| `model_init_ms` | Before `build_transformer` | After the checkpoint header, file mapping, tensor pointers, and run-buffer allocations are set up |
| `tokenizer_init_ms` | Before `build_tokenizer` | After vocabulary construction |
| `startup_ms` | Before model initialization | After model, tokenizer, and sampler setup |
| `startup_to_first_flush_ms` | Before model initialization | After the first continuation piece of the first request is flushed |
| `tokenize_ms` | At request entry before prompt allocation | After the prompt is encoded |
| `prefill_ms` | Just before the prompt forward loop | When that loop returns logits for the last prompt ID |
| `ttft_ms` | At request entry | After the first generated piece is flushed to stdout |
| `decode_ms` | Just after that first flush | Just after the last generated piece is flushed |

Use `P / prefill_seconds` for `prefill_tok_s` and `(G - 1) / decode_seconds` for `decode_tok_s`. Request time to first token (TTFT) includes tokenization, prefill, and the first selection, text conversion, and output flush. It measures the runner's output boundary. Terminal rendering happens downstream.

Each process constructs the model once. Memory mapping establishes the address range and can leave physical page reads until the weights are first used. The first request can therefore include page faults and the tokenizer's first lookup setup. A new process can still benefit from the operating system's file cache. The warm repeats keep the same loaded model and tokenizer and begin each prompt at position zero. Every position overwrites its KV entries before using them, so later requests recompute the prompt and read only the current request's prefix.

Use the [author measurements](RESULTS.md#warm-requests) to check the counting and timing boundaries after you run the lab. The Windows measurements use TinyCC. Compiler settings, hardware, and system load affect the rates.

## Explain your measurements

1. Compare the warm medians and ranges for `prefill_ms`, `ttft_ms`, and `decode_ms`. Which changed the most, and by how much? Find the generated-token numerator for your decode rate.
2. Locate `forward`, `sample`, and `fflush` in `time_request`. Explain why the first output is possible at `P - 1` and how moving a timestamp across that output changes the rate's meaning.
3. Extend the short prompt while keeping 8 output IDs and 7 warm repeats. Use the reported new `P` to explain any difference from your prediction. Each new prompt ID adds a forward call. During later decode, attention reads a longer prefix even though `G` is fixed.

Later, use the [bandwidth chapter](../../phase-2-core-concepts/05-memory-bandwidth.md) to ask which part of a forward call consumes that extra time.
