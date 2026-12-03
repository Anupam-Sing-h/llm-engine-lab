# Lab 0002 — Build a byte-level BPE tokenizer

**Mission tie:** the engine reads integers, not letters. This lab builds the machine that performs that translation — from raw Unicode text to token IDs and back — with no dependencies beyond Python’s standard library.

**The tangible win:** train a tokenizer on a corpus, encode text, inspect every token’s raw bytes, save/load the merge table, and round-trip ASCII, Hindi, emoji, and combining characters without losing information.

## Two routes

### Route A — run the reference first (15 minutes)

From the repository root:

```powershell
py -3 labs/0002-tokenizer/reference/tiny_bpe.py train --corpus labs/0002-tokenizer/corpus.txt --merges 100 --save labs/0002-tokenizer/tokenizer.json
py -3 labs/0002-tokenizer/reference/tiny_bpe.py encode --model labs/0002-tokenizer/tokenizer.json --text "the tiny tokenizer learns useful pieces. नमस्ते 🙂"
py -3 -m unittest discover -s labs/0002-tokenizer/tests -p "test_*.py"
node labs/0002-tokenizer/tests/core.test.js
node labs/0002-tokenizer/tests/special-token-core.test.js
py -3 labs/0002-tokenizer/tests/browser_smoke.py  # optional: needs Edge or Chrome
```

The encode command prints IDs, decoded pieces, and the round-tripped text. The Python tests prove the tokenizer and lesson-page properties; the Node tests prove the browser lesson’s pure BPE and special-token cores.

### Route B — implement it yourself (1–2 hours)

Open [`work/tokenizer.py`](work/tokenizer.py). It has the same public API as the reference, with four milestones:

| Milestone | Functions | What you build |
| --- | --- | --- |
| M1 | `get_pairs`, `merge_word` | Find adjacent pairs; merge all non-overlapping occurrences |
| M2 | `TinyBPE.train` | Count weighted pairs, pick the most frequent, update the corpus, repeat |
| M3 | `encode`, `decode`, `token_bytes` | Apply merge ranks; concatenate token bytes; decode UTF-8 |
| M4 | `save`, `load` | Persist the merge table and byte vocabulary as JSON |

After each milestone, run only the checks that are now possible:

```powershell
py -3 labs/0002-tokenizer/work/check_your_work.py --milestone 1  # after M1
py -3 labs/0002-tokenizer/work/check_your_work.py --milestone 2  # after M2
py -3 labs/0002-tokenizer/work/check_your_work.py --milestone 3  # after M3
py -3 labs/0002-tokenizer/work/check_your_work.py --milestone 4  # after M4
py -3 labs/0002-tokenizer/work/check_your_work.py --milestone all # final
```

Only open [`reference/tiny_bpe.py`](reference/tiny_bpe.py) after attempting the corresponding function. Compare line by line; the reference is an answer key, not a transcription target.

## What is real vs simplified

**Real:**
- UTF-8 bytes are the base vocabulary: ids 0–255.
- BPE training counts adjacent symbol pairs weighted by corpus frequency.
- Each learned merge creates one new vocabulary entry.
- Encoding applies the lowest-ranked available merge first.
- Decoding concatenates bytes and reconstructs the original Unicode text.

**Simplified on purpose:**
- The pre-tokenizer is `\w+|[^\w\s]|\s+`, not GPT-2’s exact Unicode regex. It keeps merge boundaries visible.
- No special tokens, Unicode normalization, caching, or production-speed data structures.
- Training is O(merges × corpus symbols), which is fine for a tiny corpus and terrible for a web crawl — that gap is where real tokenizer engineering begins.

## Experiments (do these after M4)

Train several models and encode the same text:

```powershell
py -3 labs/0002-tokenizer/reference/tiny_bpe.py train --corpus labs/0002-tokenizer/corpus.txt --merges 0   --save labs/0002-tokenizer/tok-0.json
py -3 labs/0002-tokenizer/reference/tiny_bpe.py train --corpus labs/0002-tokenizer/corpus.txt --merges 10  --save labs/0002-tokenizer/tok-10.json
py -3 labs/0002-tokenizer/reference/tiny_bpe.py train --corpus labs/0002-tokenizer/corpus.txt --merges 50  --save labs/0002-tokenizer/tok-50.json
py -3 labs/0002-tokenizer/reference/tiny_bpe.py train --corpus labs/0002-tokenizer/corpus.txt --merges 200 --save labs/0002-tokenizer/tok-200.json
```

Record in `LOG.md`:

| Merges | Vocabulary size | Tokens for the test sentence | Bytes / token |
| --- | --- | --- | --- |
| 0 | 256 | | |
| 10 | 266 | | |
| 50 | 306 | | |
| 200 | 456 | | |

Questions to answer from your measurements:
1. Why does token count fall as merge count rises?
2. Why does the 0-merge model still round-trip Hindi and emoji perfectly?
3. What happens if you remove pre-tokenization and allow merges across spaces? (Predict first; then change the regex to `r"\S+"` or disable it.)
4. Why can a token’s decoded text be invalid UTF-8 on its own, while the full token sequence still decodes correctly?

## Compare with Stories15M

Use the same text with both tokenizers, including two leading spaces. Predict which IDs represent the leading spaces and count whether each list includes a beginning-of-sequence token (BOS). With the 100-merge teaching tokenizer from Route A, run this from the repository root:

```powershell
py -3 labs/0002-tokenizer/reference/tiny_bpe.py encode --model labs/0002-tokenizer/tokenizer.json --text "  One day"
```

For the Stories15M side, build the [pinned C probe](../../phase-3-build-numpy/tests/README.md#build-the-c-probe). In the same POSIX shell, pass the literal UTF-8 bytes as hex to preserve both spaces:

```bash
"$LLAMA2C/fp32_probe" "$STORIES15M" "$LLAMA2C/tokenizer.bin" encode 20204f6e6520646179
```

If a C compiler is unavailable, the [NumPy reference](../../phase-3-build-numpy/reference/nano_engine.py) can run the Stories15M tokenizer directly with its [pinned `tokenizer.bin`](../../phase-3-build-numpy/tests/RESULTS.md#inputs-and-build) and NumPy installed. Set `LLAMA2C` to the pinned checkout. From the repository root in PowerShell:

```powershell
$env:LLAMA2C = "$HOME/src/llama2.c"
$env:PYTHONPATH = 'phase-3-build-numpy/reference'
@'
import os
from pathlib import Path
from nano_engine import encode, load_vocab

tokenizer = Path(os.environ['LLAMA2C']) / 'tokenizer.bin'
vocab, btoi, scores = load_vocab(tokenizer, 32000)
ids = encode('  One day', vocab, btoi, scores)
print(ids)
print([vocab[token] for token in ids])
'@ | py -3 -
```

<details>
<summary>Check the fixed example</summary>

| Tokenizer | IDs | Token count |
| --- | --- | ---: |
| Teaching BPE, 100 merges | `32, 32, 79, 277, 32, 100, 97, 121` | 8 |
| Stories15M | `1, 259, 3118, 2462` | 4 including BOS |

The teaching tokenizer uses byte ID 32 twice for the leading spaces and has no BOS. Stories15M starts with BOS ID 1. Its vocabulary has a two-space piece and pieces for ` One` and ` day`. The encoder inserts a dummy leading space for nonempty prompts, and the decoder removes that extra space after BOS, so the original two spaces are recovered. Compare pieces within each vocabulary. Now remove one leading space, predict the change, and run both encoders again.

</details>

## Stretch: inspect another tokenizer

[`inspect_with_hf.py`](inspect_with_hf.py) prints real tokens, IDs, and bytes from a Hugging Face tokenizer. It downloads tokenizer files only — not model weights.

```powershell
py -3 -m pip install transformers sentencepiece
py -3 labs/0002-tokenizer/inspect_with_hf.py --model gpt2 --text "Hello 🙂"
py -3 labs/0002-tokenizer/inspect_with_hf.py --model Qwen/Qwen2.5-0.5B-Instruct
```

Compare the real tokenizer to your toy one:
- Which common pieces did your corpus teach?
- How does GPT-2 display a leading space (`Ġ`)?
- Which special tokens does the instruct model reserve?
- Does the chat template add structural tokens your raw text did not contain?

## Debugging checklist

If round-trip fails:
1. Are you concatenating **bytes**, not decoded Python strings?
2. Did a merge cross a pre-tokenized piece boundary?
3. Are merge ranks applied lowest-number-first?
4. Does `merge_word` skip two positions after a merge (non-overlapping)?
5. Are you decoding UTF-8 only after joining the full token sequence?

If token count never falls:
- Your pair counts are probably wrong, or you are not updating the corpus after each merge.
- Print the first five chosen pairs and compare them to the browser BPE playground’s merge trace.

## Exit criteria

You are done when you can:
- explain training vs encoding without notes;
- predict how a new merge changes a sample tokenization;
- prove byte-level BPE has no unknown-character fallback for valid Unicode;
- explain why a token can split a multi-byte character;
- run the reference tests and get all green;
- implement the stub and pass `check_your_work.py`.
