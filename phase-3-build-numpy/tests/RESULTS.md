# Assignment R verification record

Verified on 3 December 2026 on the Ryzen 7 5800H CPU in Ubuntu 26.04 under WSL2. The build used GCC 15.2.0, `-O2 -ffp-contract=off`, and no OpenMP. The NumPy run used Python 3.14.4, NumPy 2.4.4, and `OPENBLAS_NUM_THREADS=1`. Follow the [build and check commands](README.md) from `phase-3-build-numpy/`.

## Inputs and build

The upstream revision is `350e04fe35433e6d2941dce5a1f53308f87058eb`. The C CLI builds from its unmodified FP32 `run.c`. The probe compiles the same file and calls its existing checkpoint, forward, and tokenizer functions. The separate `runq.c` expects a versioned quantized checkpoint. [Pinned FP32 source](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c) · [Pinned quantized source](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/runq.c)

| File | Bytes | SHA-256 | Source |
| --- | ---: | --- | --- |
| `stories15M.bin` | 60,816,028 | `cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a` | [TinyLlamas revision 0bd21da](https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories15M.bin) |
| `tokenizer.bin` | 433,869 | `50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361` | [Pinned llama2.c checkout](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.bin) |

The original NumPy CLI on the same checkpoint and prompt exited with `ValueError: bad magic 288: not a llama2.c checkpoint`. The repaired CLI read `(288, 768, 6, 6, 6, 32000, 256)`, mapped the embeddings at byte 28, and reused them as the classifier. The Q weights had shape `(6, 288, 288)`.

## Full-logit comparison

`python3 tests/verify_fp32.py` replayed the fixed IDs from the [protocol](README.md#check-b-compare-full-logits-on-fixed-ids) before running either tokenizer. The C and NumPy files each contained 416,000 logits, or 1,664,000 bytes. The top-five IDs matched at every position.

| Position | Input ID | Cosine | Maximum absolute error | Highest-scoring ID |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 1.000000000000 | 3.00e-5 | 9038 |
| 3 | 29892 | 0.999999999999 | 5.72e-5 | 263 |
| 12 | 15709 | 1.000000000000 | 1.34e-5 | 24706 |

A second readback with native Windows Python 3.12.7 and NumPy 1.26.4 against the same C logits produced a maximum error of `5.34e-5`. The fixture uses `2e-4` absolute tolerance, about 3.5 times the largest observed error. This leaves room for FP32 accumulation and math-library differences on this fixture. The cosine and top-five checks also run at every position.

## Tokenizer and generation

The two encoders returned the same IDs, including BOS, for the empty prompt, the fixed logit prompt, and both changed prompts below. NumPy decoded the Unicode prompt back to its original text.

| Prompt | IDs from both encoders |
| --- | --- |
| `''` | `[1]` |
| `'Once'` | `[1, 9038]` |
| `'  One day'` | `[1, 259, 3118, 2462]` |
| `' héllo wörld 🧪'` | `[1, 29871, 298, 3610, 417, 281, 1340, 430, 29871, 243, 162, 170, 173]` |

- C `./run "$STORIES15M" -z tokenizer.bin -i "Once" -n 8 -t 0` and NumPy `python3 reference/nano_engine.py -m "$STORIES15M" -z "$LLAMA2C/tokenizer.bin" -p "Once" -n 8 -t 0 --probe` printed `Once upon a time, there was a`. All seven generated IDs matched. The NumPy probe ran at position 1 with input ID 9038 and selected ID 2501.
- The fixed prompt at `-n 32 -t 0` produced 20 matching generated IDs and identical text ending in `Tom. Lily ran to`. Neither greedy stream had a mismatching token.
- At `-n 1`, the fixed prompt echoed `One` with no generated ID. The empty prompt generated ID 9038 and printed `Once`.
- With 256 input IDs and `-n 0`, both CLIs printed the same output and selected a token after the last prompt ID. NumPy reported 256 forward steps.
- Two NumPy CLI runs with `-t 0.8 --topp 0.9 -s 42` printed the same continuation.

`python3 -m unittest discover -s tests -v` passed five regressions. They cover the legacy header and classifier sign, truncated weights, scored merges and byte fallback, SiLU, and sampling and context boundaries.

The native MSVC and macOS C builds remain unmeasured. To record either, run the [build and reference checks](README.md) on that device and save the compiler version, CLI output, maximum error, cosine, and first mismatching generated ID. The WSL CPU run completes Assignment R.
