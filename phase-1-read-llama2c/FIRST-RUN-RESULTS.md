# Assignment A, unit 0.1 first-run record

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

The macOS CPU instructions are documented in the [CPU setup](../phase-0-foundations/04-environment-setup-windows.md#macos-with-apple-clang). To verify them on Apple silicon, build and run the same commands in Terminal. Record the macOS and Clang versions, both artifact digests, the continuation, and `achieved tok/s`.

Continue from this run with [unit 0.2](../phase-0-foundations/03-math-toolkit.md#row-major-indexing). Use one small matrix in Python and C to predict a row-major offset and check it against the values each program prints.
