#!/usr/bin/env python3
"""Milestone-aware checks for YOUR implementation in work/tokenizer.py.

Examples:
    py -3 labs/0002-tokenizer/work/check_your_work.py --milestone 1
    py -3 labs/0002-tokenizer/work/check_your_work.py --milestone 2
    py -3 labs/0002-tokenizer/work/check_your_work.py --milestone 3
    py -3 labs/0002-tokenizer/work/check_your_work.py --milestone 4
    py -3 labs/0002-tokenizer/work/check_your_work.py --milestone all
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tokenizer import TinyBPE, get_pairs, merge_word, pretokenize  # noqa: E402


def check_m1() -> None:
    assert pretokenize("hello world") == ["hello", " ", "world"]
    assert get_pairs([1, 2, 3]) == {(1, 2), (2, 3)}
    assert merge_word([1, 2, 1, 2], 1, 2, 99) == (99, 99)


def check_m2() -> None:
    model = TinyBPE.train("lower lower lowest newest widest. " * 20, num_merges=40)
    assert len(model.merges) == 40
    assert len(model.id_to_bytes) == 256 + 40


def check_m3() -> None:
    base = TinyBPE.train("anything", num_merges=0)
    for text in ["hello", "नमस्ते", "🙂", "e\u0301"]:
        assert base.encode(text) == list(text.encode("utf-8"))
        assert base.decode(base.encode(text)) == text

    model = TinyBPE.train("lower lower lowest newest widest. " * 20, num_merges=40)
    text = "the tiny tokenizer learns useful pieces. नमस्ते 🙂"
    ids = model.encode(text)
    assert model.decode(ids) == text
    assert len(ids) < len(text.encode("utf-8")), "merges should compress this text"


def check_m4() -> None:
    model = TinyBPE.train("the tiny tokenizer learns pieces. " * 20, num_merges=30)
    text = "hello नमस्ते 🙂"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tokenizer.json"
        model.save(path)
        loaded = TinyBPE.load(path)
    assert loaded.encode(text) == model.encode(text)
    assert loaded.decode(loaded.encode(text)) == text


def main() -> None:
    parser = argparse.ArgumentParser(description="Check your Lab 0002 tokenizer by milestone")
    parser.add_argument("--milestone", choices=["1", "2", "3", "4", "all"], default="all")
    args = parser.parse_args()
    checks = {"1": check_m1, "2": check_m2, "3": check_m3, "4": check_m4}
    selected = list(checks) if args.milestone == "all" else [args.milestone]
    for milestone in selected:
        checks[milestone]()
        print(f"M{milestone} passed")


if __name__ == "__main__":
    main()
