#!/usr/bin/env python3
"""Quick checks for YOUR implementation in work/tokenizer.py.

Run: py -3 labs/0002-tokenizer/work/check_your_work.py
The full reference test suite lives in labs/0002-tokenizer/tests/.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tokenizer import TinyBPE, get_pairs, merge_word, pretokenize  # noqa: E402


def main() -> None:
    assert pretokenize("hello world") == ["hello", " ", "world"]
    assert get_pairs([1, 2, 3]) == {(1, 2), (2, 3)}
    assert merge_word([1, 2, 1, 2], 1, 2, 99) == (99, 99)

    base = TinyBPE.train("anything", num_merges=0)
    for text in ["hello", "नमस्ते", "🙂", "e\u0301"]:
        assert base.encode(text) == list(text.encode("utf-8"))
        assert base.decode(base.encode(text)) == text

    model = TinyBPE.train("lower lower lowest newest widest. " * 20, num_merges=40)
    text = "the tiny tokenizer learns useful pieces. नमस्ते 🙂"
    ids = model.encode(text)
    assert model.decode(ids) == text
    assert len(ids) < len(text.encode("utf-8")), "merges should compress this text"
    print("your tokenizer passes the quick checks")


if __name__ == "__main__":
    main()
