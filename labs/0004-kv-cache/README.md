# Lab 0004 · Build and measure a KV cache

Build a cache for one attention head. Then make the cached and replayed attention loops produce the same output while counting how much work each loop does. Allow 30–45 minutes. The trace needs Python 3.9 or later and runs offline.

## Predict, then run

Each position supplies a scalar query, key, and value. The query scores every visible key. Softmax turns the scores into weights, which the head uses to average the corresponding values. The head dimension is one, so the usual scale factor `1 / sqrt(head_size)` is one. Each toy hidden state already exposes the three coordinates that the query, key, and value projections select.

| Position | Query | Key | Value |
| --- | ---: | ---: | ---: |
| 1 | 1 | 0 | 2 |
| 2 | 1 | ln(2) | 8 |
| 3 | −1 | ln(2) | 4 |
| 4 | 1 | 0 | 10 |

On paper, find the output at position 2. Then sketch the number of key/value pairs each path computes at the four positions. Count each position scored by the newest query once, even though the old pairs are already in memory.

From the repository root, run on Windows:

```powershell
py -3 labs/0004-kv-cache/trace_cache.py
py -3 -m unittest discover -s labs/0004-kv-cache
```

On macOS or Linux, run the same commands with `python3` in place of `py -3`. If the Windows launcher points to a missing install, invoke the full path to your working `python.exe` instead.

| Position | Replay output | Cached output |
| --- | ---: | ---: |
| 1 | 2 | 2 |
| 2 | 6 | 6 |
| 3 | 4 | 4 |
| 4 | 6 | 6 |

At position 2, the softmax shares are `1/3` and `2/3`, so the output is `(2 + 2 × 8) / 3 = 6`. Replay projects `1 + 2 + 3 + 4 = 10` pairs. The cache projects `1 + 1 + 1 + 1 = 4` pairs. Both traces count `1 + 2 + 3 + 4 = 10` scored positions. This replay loop rebuilds the key/value pairs for the newest query only. A full transformer forward pass repeated over every prefix can also recompute older queries, attention outputs, and other layer work.

## Rebuild the cache

1. Make a scratch copy of this lab directory. In your copy, implement `cached_attention` again from memory. Keep the signature and `Trace` fields. Try a two-position sequence by hand before running `test_trace_cache.py` with `unittest` discovery against your copy.
2. In the cached path, pass `cache[:-1]` into `attend` and predict the failure. The first query has no visible keys, so `max(scores)` fails. Now pass `cache[:-1]` at position 2 only. The output falls from 6 to 2. Run the tests, then restore the original call.
3. Add `window` to both paths as a positive integer. Use the last `window` entries, including the current token. Keep total projections and positions scored separate, and evict old entries from the cached path. With `window=2`, both paths should score `1 + 2 + 2 + 2 = 7` positions. If replay rebuilds only the visible pairs, it should project 7 pairs. The cached path still projects 4.
4. Stretch. Run two requests that share the first two positions. Copy the shared cache prefix into an independent list for each request before advancing it. Check that advancing one branch leaves the output of the other unchanged. Explain how an engine could share a read-only page and allocate writable space once the requests diverge.

## Predict the bytes of a real cache

For the Stories15M configuration used in this course, multiply `2 × 6 × 6 × 48 × 256 × 4`. The two buffers are keys and values. The factors are layers, KV heads, head dimension, positions, and bytes per FP32 element. The script computes **3,538,944 bytes**, or **3.375 MiB**. This counts the two buffers for one sequence. For each buffer, `6 × 256 × (6 × 48) × 4 = 1,769,472` bytes.

If you already have the Phase 1 C engine and checkpoint, run the cache portion of Exercise E4. Print the cache byte count near the two K/V allocations in `malloc_run_state`. Use the loaded model configuration and the size of an element in the allocated buffers. Compare the sum with 3,538,944 if your checkpoint has the same configuration. Record the predicted and observed byte counts. [Exercise E4](../../phase-1-read-llama2c/03-exercises.md) · [Upstream allocations](https://github.com/karpathy/llama2.c/blob/master/run.c#L70-L82) · [Lab log](../../LOG.md).

The Python run counts operations. To compare runtime on real hardware, keep the model, starting context, output length, batch size, and cache format fixed for each trial. Warm up each configuration first. Record time to first token and the average time between generated tokens separately.
