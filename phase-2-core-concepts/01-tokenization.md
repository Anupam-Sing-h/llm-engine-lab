# 01 — Tokenization

The tokenizer turns a prompt into the integers that select rows of the model's embedding table. Trace one word through the encoder to see how it chooses those integers.

## 1. Why tokens at all

One token per character makes long words expensive in context positions. One entry per word makes new names and spellings hard to cover. A subword vocabulary gives frequent strings their own IDs and represents rarer strings with shorter pieces.

Byte-level BPE starts with 256 byte values, enough to encode every Unicode string as UTF-8. The original Llama and Llama 2 use SentencePiece, which can train either a BPE or a Unigram model. Their vocabularies reserve IDs 1 and 2 for the beginning and end of a sequence.

## 2. BPE: the real algorithm

During training, the byte-level lab starts each piece as bytes and counts adjacent pairs within each piece across the corpus. It adds the most frequent pair to the merge table and replaces each non-overlapping occurrence with the new token. Training repeats until it reaches the merge limit or runs out of pairs.

During encoding, the lab uses the saved table. Within each piece, it applies the earliest available rule and repeats until no rule applies. The rule's rank determines when it runs. A token ID identifies the vocabulary entry the model receives.

SentencePiece can represent a space with the marker `▁`. A piece such as `▁the` includes a word boundary. Normalization and a possible space prefix at the start of a sentence also affect which pieces appear.

## 3. How the C engine chooses a merge

In upstream `run.c`, `build_tokenizer` reads the maximum token length from the first integer of the tokenizer file. Each vocabulary entry then stores a score, a length, and the bytes of the piece. [Read the C tokenizer](https://github.com/karpathy/llama2.c/blob/master/run.c).

`encode` adds a space prefix for nonempty input and looks up each UTF-8 code point, using byte IDs as a fallback. It checks each adjacent pair to see whether the joined piece exists in the vocabulary. It merges the candidate with the highest score and repeats.

Try this by hand. Start with `a b c`. Suppose `ab` has score 2, `bc` has score 5, and `abc` has no vocabulary entry. Which pieces does the merge loop leave? Check your answer against the Phase 3 encoder below.

## 4. Special tokens and chat templates

Chat models use control tokens to mark roles and turn boundaries. An application formats each message with the model's own chat template. Here is an illustrative token sequence.

```
<|user|>Hi<|end|><|assistant|>
```

Two engine-level consequences:

1. The engine must know the template to turn a chat UI into raw text (this is why llama.cpp and friends keep a per-model template in GGUF metadata — Phase 5 doc 01 will show you the key: `tokenizer.chat_template`).
2. Encode user-entered marker strings such as `<|end|>` as ordinary message text, or reject them. Insert control IDs when the trusted template calls for them.

**Drill 2:** In a real engine (LM Studio/Ollama with a small model), enable request/response logging and inspect the *token stream* that a chat actually produced. Find the template, the BOS, and the turn markers in the raw form. You've been using this all along; now you can read it.

## 5. The checklist you'll carry into Phase 3

The Phase 3 NumPy encoder picks the longest matching prefix at each byte position. In the hand exercise, it takes `ab` first and leaves `ab | c`. The C merge loop picks the higher-scoring `bc` first and leaves `a | bc`. Both encodings spell the same text. [Read the NumPy encoder](../phase-3-build-numpy/reference/nano_engine.py).

When you implement the NumPy exercise, check that it prepends BOS once, advances past every match, and terminates when it encounters a byte it cannot match. It skips unmatched bytes, so include one in a test to see where text can be lost. For the byte-level BPE lab, check the stronger condition that decoding restores every input byte.
