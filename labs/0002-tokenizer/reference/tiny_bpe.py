#!/usr/bin/env python3
"""tiny_bpe.py — a complete, dependency-free byte-level BPE tokenizer.

This is the reference implementation for Lab 0002. It is intentionally small
and slow: the point is to see every step, not to beat tiktoken.

What is real:
  * UTF-8 bytes are the base vocabulary (ids 0..255)
  * BPE training counts adjacent symbol pairs and learns merges
  * encoding applies merge ranks deterministically
  * decoding concatenates token bytes and decodes UTF-8

What is simplified:
  * the pre-tokenizer is a toy Unicode-aware regex, not GPT-2's exact pattern
  * no special tokens, normalization, caching, or production optimizations
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

BASE_VOCAB_SIZE = 256
# Keeps words, numbers, punctuation, and whitespace in separate pieces so BPE
# never learns a merge that crosses a piece boundary. Production GPT-2 uses a
# richer Unicode regex; see the lesson's primary sources.
TOY_PRETOKENIZER = re.compile(r"\w+|[^\w\s]|\s+", re.UNICODE)


def pretokenize(text: str) -> list[str]:
    """Split text into pieces that BPE is allowed to merge within."""
    return TOY_PRETOKENIZER.findall(text)


def get_pairs(word: Sequence[int]) -> set[tuple[int, int]]:
    """All adjacent symbol pairs in one piece."""
    return set(zip(word, word[1:]))


def merge_word(word: Sequence[int], a: int, b: int, new_id: int) -> tuple[int, ...]:
    """Merge every non-overlapping occurrence of (a, b) into new_id."""
    out: list[int] = []
    i = 0
    while i < len(word):
        if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


@dataclass
class TinyBPE:
    """A trained byte-level BPE model."""

    merges: list[tuple[int, int]]
    id_to_bytes: list[bytes]

    @classmethod
    def train(cls, text: str, num_merges: int = 100) -> "TinyBPE":
        if num_merges < 0:
            raise ValueError("num_merges must be non-negative")

        # Each piece becomes a tuple of byte ids. Frequencies weight pair counts.
        word_freqs: Counter[tuple[int, ...]] = Counter(
            tuple(piece.encode("utf-8")) for piece in pretokenize(text)
        )
        merges: list[tuple[int, int]] = []
        id_to_bytes: list[bytes] = [bytes([i]) for i in range(BASE_VOCAB_SIZE)]

        for _ in range(num_merges):
            pair_freqs: Counter[tuple[int, int]] = Counter()
            for word, freq in word_freqs.items():
                for pair in zip(word, word[1:]):
                    pair_freqs[pair] += freq
            if not pair_freqs:
                break

            # Highest frequency wins; lexicographic tie-break keeps runs stable.
            best_pair = min(pair_freqs, key=lambda pair: (-pair_freqs[pair], pair))
            new_id = len(id_to_bytes)
            merges.append(best_pair)
            id_to_bytes.append(id_to_bytes[best_pair[0]] + id_to_bytes[best_pair[1]])

            updated: Counter[tuple[int, ...]] = Counter()
            for word, freq in word_freqs.items():
                updated[merge_word(word, best_pair[0], best_pair[1], new_id)] += freq
            word_freqs = updated

        return cls(merges=merges, id_to_bytes=id_to_bytes)

    def encode(self, text: str) -> list[int]:
        """Text -> token ids, applying the lowest-ranked available merge first."""
        ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        tokens: list[int] = []
        for piece in pretokenize(text):
            symbols = list(piece.encode("utf-8"))
            while len(symbols) > 1:
                candidates = [pair for pair in get_pairs(symbols) if pair in ranks]
                if not candidates:
                    break
                best = min(candidates, key=lambda pair: ranks[pair])
                new_id = BASE_VOCAB_SIZE + ranks[best]
                symbols = list(merge_word(symbols, best[0], best[1], new_id))
            tokens.extend(symbols)
        return tokens

    def decode(self, token_ids: Iterable[int]) -> str:
        """Token ids -> original text. Strict UTF-8: cut sequences may fail."""
        raw = b"".join(self.id_to_bytes[token_id] for token_id in token_ids)
        return raw.decode("utf-8")

    def token_bytes(self, token_ids: Iterable[int]) -> list[bytes]:
        return [self.id_to_bytes[token_id] for token_id in token_ids]

    def save(self, path: str | Path) -> None:
        data = {
            "format": "tiny-bpe-v1",
            "merges": [[a, b] for a, b in self.merges],
            "id_to_bytes_hex": [b.hex() for b in self.id_to_bytes],
        }
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TinyBPE":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != "tiny-bpe-v1":
            raise ValueError("unsupported tiny BPE file format")
        id_to_bytes = [bytes.fromhex(h) for h in data["id_to_bytes_hex"]]
        if len(id_to_bytes) < BASE_VOCAB_SIZE:
            raise ValueError("missing base byte vocabulary")
        if id_to_bytes[:BASE_VOCAB_SIZE] != [bytes([i]) for i in range(BASE_VOCAB_SIZE)]:
            raise ValueError("base vocabulary is not byte ordered")
        merges = [tuple(pair) for pair in data["merges"]]
        if len(id_to_bytes) != BASE_VOCAB_SIZE + len(merges):
            raise ValueError("merge table and vocabulary length disagree")
        return cls(merges=merges, id_to_bytes=id_to_bytes)


def main() -> None:
    # Windows consoles often default to cp1252. The tokenizer is Unicode-aware,
    # so make the CLI Unicode-aware too.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Tiny byte-level BPE trainer/encoder")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train merges from a text corpus")
    train.add_argument("--corpus", required=True)
    train.add_argument("--merges", type=int, default=100)
    train.add_argument("--save", required=True)

    encode = sub.add_parser("encode", help="encode text with a saved model")
    encode.add_argument("--model", required=True)
    encode.add_argument("--text", required=True)

    decode = sub.add_parser("decode", help="decode token ids")
    decode.add_argument("--model", required=True)
    decode.add_argument("--ids", type=int, nargs="+", required=True)

    args = parser.parse_args()
    if args.command == "train":
        model = TinyBPE.train(Path(args.corpus).read_text(encoding="utf-8"), args.merges)
        model.save(args.save)
        print(f"trained {len(model.merges)} merges; vocabulary={len(model.id_to_bytes)}")
    elif args.command == "encode":
        model = TinyBPE.load(args.model)
        ids = model.encode(args.text)
        pieces = model.token_bytes(ids)
        print(json.dumps({
            "ids": ids,
            "pieces": [p.decode("utf-8", errors="backslashreplace") for p in pieces],
            "decoded": model.decode(ids),
        }, ensure_ascii=False, indent=2))
    elif args.command == "decode":
        model = TinyBPE.load(args.model)
        print(model.decode(args.ids))


if __name__ == "__main__":
    main()
