#!/usr/bin/env python3
"""Your Lab 0002 tokenizer — fill the TODO functions, then run check_your_work.py.

Keep the API identical to reference/tiny_bpe.py so the same checks can run.
Do not open the reference until you have attempted each function yourself.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

BASE_VOCAB_SIZE = 256
TOY_PRETOKENIZER = re.compile(r"\w+|[^\w\s]|\s+", re.UNICODE)


def pretokenize(text: str) -> list[str]:
    """Provided: pieces are merge boundaries. Production tokenizers use richer
    patterns; this toy splitter keeps words, punctuation, and whitespace apart."""
    return TOY_PRETOKENIZER.findall(text)


def get_pairs(word):
    """TODO M1: return the set of adjacent (left, right) symbol pairs."""
    raise NotImplementedError("M1: get_pairs")


def merge_word(word, a, b, new_id):
    """TODO M1: merge every non-overlapping (a, b) into new_id, left to right."""
    raise NotImplementedError("M1: merge_word")


class TinyBPE:
    def __init__(self, merges, id_to_bytes):
        self.merges = merges
        self.id_to_bytes = id_to_bytes

    @classmethod
    def train(cls, text: str, num_merges: int = 100):
        """TODO M2:
        1. pre-tokenize; represent each piece as UTF-8 byte ids
        2. count adjacent pairs, weighted by piece frequency
        3. pick the most frequent pair (stable tie-break)
        4. append the merge and its bytes to the vocabulary
        5. update all pieces; repeat
        """
        raise NotImplementedError("M2: train")

    def encode(self, text: str) -> list[int]:
        """TODO M3: for each pre-tokenized piece, repeatedly apply the
        lowest-ranked available merge until no learned pair remains."""
        raise NotImplementedError("M3: encode")

    def decode(self, token_ids) -> str:
        """TODO M3: concatenate token bytes, then decode UTF-8 strictly."""
        raise NotImplementedError("M3: decode")

    def token_bytes(self, token_ids):
        """TODO M3: return the raw bytes for each token id."""
        raise NotImplementedError("M3: token_bytes")

    def save(self, path):
        """TODO M4: JSON with format, merges, and id_to_bytes_hex."""
        raise NotImplementedError("M4: save")

    @classmethod
    def load(cls, path):
        """TODO M4: rebuild a model from the JSON file."""
        raise NotImplementedError("M4: load")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Your tiny byte-level BPE")
    sub = p.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--corpus", required=True)
    train.add_argument("--merges", type=int, default=100)
    train.add_argument("--save", required=True)
    enc = sub.add_parser("encode")
    enc.add_argument("--model", required=True)
    enc.add_argument("--text", required=True)
    args = p.parse_args()

    if args.command == "train":
        text = Path(args.corpus).read_text(encoding="utf-8")
        model = TinyBPE.train(text, args.merges)
        model.save(args.save)
        print(f"trained {len(model.merges)} merges")
    else:
        model = TinyBPE.load(args.model)
        ids = model.encode(args.text)
        print(json.dumps({"ids": ids, "decoded": model.decode(ids)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
