# Units 2.1–2.3 author verification

Verified on 3 December 2026 with Windows Python 3.12.7, NumPy 1.26.4, Node 22.22.2, and Chrome 158.0.8127.91. The checks use the course reference and browser controls.

| Unit | What was exercised | Observed result |
| --- | --- | --- |
| 2.1 [Tokenizer](https://anupam-sing-h.github.io/llm-engine-lab/lessons/0002-the-tokenizer.html) | Trained the teaching BPE on the lab corpus with 100 merges. Encoded the same input with both it and the pinned Stories15M tokenizer through the NumPy reference. Ran the lesson's browser smoke harness. | With two leading spaces, the teaching tokenizer produced eight IDs and Stories15M produced `[1, 259, 3118, 2462]` including BOS 1. Both decoded to the original string. Removing one space reduced the teaching result to seven IDs and changed the Stories15M whitespace ID from `259` to `29871`. The browser harness passed at 375 and 1100 px. With nine rules it split `newest` into `new est`, with ten into `newest`. |
| 2.2 [Sampling](https://anupam-sing-h.github.io/llm-engine-lab/lessons/0003-softmax-and-sampling.html) | Drove the four-logit widget with the keyboard at 375 and 1100 px. Kept draw `0.80` for the first three settings. | Initial softmax was `64.39%, 23.69%, 8.71%, 3.21%`. At `T=1, k=4, p=0.90`, top-p removed the last candidate and the draw chose `floor`. At `T=2`, all four survived and the draw chose `couch`. At `T=2, k=2`, the two remaining shares were `62.25%` and `37.75%`, and the draw chose `floor`. At `T=0`, the greedy branch chose `mat` at both `0.80` and `0.99`. |
| 2.3 [KV cache](https://anupam-sing-h.github.io/llm-engine-lab/lessons/0004-the-kv-cache.html) | Ran the offline trace and stepped through all four browser positions with Enter at 375 and 1100 px. Varied the browser sequence count and prefix. | Both paths returned `2, 6, 4, 6`. Replay projected 10 K/V pairs and the cache projected 4. Both scored 10 positions. Stories15M FP32 used 3,538,944 bytes for one 256-position sequence and 7,077,888 for two. The BF16 grouped-query preset used 536,870,912 bytes. Sharing the six-token prefix with four-token blocks saved one of six physical blocks. Editing the first token left all six blocks private. |

Lesson 0002 now links a [fixed comparison](../labs/0002-tokenizer/README.md#compare-with-stories15m) and describes the reference's scored-merge encoder. Stories15M `tokenizer.bin` matched SHA-256 `50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361`. The pinned C probe independently confirmed the NumPy IDs for both inputs. With `Invoke-AssignmentAC` from the [Windows C verification](../phase-1-read-llama2c/FIRST-RUN-RESULTS.md#fresh-c-verification-on-windows-cpu), `Invoke-AssignmentAC $probe $tokenizer encode 20204f6e6520646179` returned `1 259 3118 2462` and `Invoke-AssignmentAC $probe $tokenizer encode 204f6e6520646179` returned `1 29871 3118 2462`.

From the course root, the Python and Node checks used these commands. If the Python launcher points to a missing install, set `$python` to the full path to a working `python.exe`.

```powershell
$python = "$HOME/anaconda3/python.exe"
$training = (New-TemporaryFile).FullName
& $python labs/0002-tokenizer/reference/tiny_bpe.py train --corpus labs/0002-tokenizer/corpus.txt --merges 100 --save $training
& $python labs/0002-tokenizer/reference/tiny_bpe.py encode --model $training --text '  One day'
& $python labs/0002-tokenizer/reference/tiny_bpe.py encode --model $training --text ' One day'
& $python -m unittest discover -s labs/0002-tokenizer/tests -p 'test_*.py'
node labs/0002-tokenizer/tests/core.test.js
node labs/0002-tokenizer/tests/special-token-core.test.js
& $python labs/0004-kv-cache/trace_cache.py
& $python -m unittest discover -s labs/0004-kv-cache -p test_trace_cache.py
```

All 21 tokenizer Python tests, both Node suites, all six attention tests, and both course-renderer link tests passed. Playwright served the current checkout from a local route and opened `labs/0002-tokenizer/tests/browser-smoke.html` and the two subsequent lesson pages. The existing smoke harness returned `PASS` for both widths. On Lesson 0003, press End on Temperature, press Left twice on Top-k, then press Home on Temperature and End on Draw. On Lesson 0004, press Enter four times on Next step, press Up on Independent sequences, activate the 32-layer GQA preset, and select Edit the first token under Request B. The sampling and cache pages fit both widths without horizontal scrolling.
