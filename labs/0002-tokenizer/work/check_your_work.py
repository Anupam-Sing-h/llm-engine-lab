#!/usr/bin/env python3
"""Milestone-aware checks for YOUR implementation in work/tokenizer.py.

Examples:
    py -3 labs/0002-tokenizer/work/check_your_work.py --milestone 1
    py -3 labs/0002-tokenizer/work/check_your_work.py --milestone 2
    py -3 labs/0002-tokenizer/work/check_your_work.py --milestone 3
    py -3 labs/0002-tokenizer/work/check_your_work.py --milestone 4
    py -3 labs/0002-tokenizer/work/check_your_work.py --milestone all

The check functions accept a tokenizer module as an argument so the test suite
can run the exact same milestones against the shipped reference implementation.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parent / "corpus.txt"


def check_m1(module) -> None:
    assert module.pretokenize("hello world") == ["hello", " ", "world"]
    assert module.get_pairs([1, 2, 3]) == {(1, 2), (2, 3)}
    assert module.merge_word([1, 2, 1, 2], 1, 2, 99) == (99, 99)


def check_m2(module) -> None:
    corpus = CORPUS.read_text(encoding="utf-8")
    model = module.TinyBPE.train(corpus, num_merges=40)
    assert len(model.merges) == 40
    assert len(model.id_to_bytes) == 256 + 40


def check_m3(module) -> None:
    base = module.TinyBPE.train("anything", num_merges=0)
    for text in ["hello", "नमस्ते", "🙂", "e\u0301"]:
        assert base.encode(text) == list(text.encode("utf-8"))
        assert base.decode(base.encode(text)) == text

    corpus = CORPUS.read_text(encoding="utf-8")
    model = module.TinyBPE.train(corpus, num_merges=40)
    text = "the tiny tokenizer learns useful pieces. नमस्ते 🙂"
    ids = model.encode(text)
    assert model.decode(ids) == text

    covered = "lower lowest newest widest"
    assert len(model.encode(covered)) < len(covered.encode("utf-8")), "merges should compress text seen in training"


def check_m4(module) -> None:
    corpus = CORPUS.read_text(encoding="utf-8")
    model = module.TinyBPE.train(corpus, num_merges=30)
    text = "hello नमस्ते 🙂"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tokenizer.json"
        model.save(path)
        loaded = module.TinyBPE.load(path)
    assert loaded.encode(text) == model.encode(text)
    assert loaded.decode(loaded.encode(text)) == text


def main() -> None:
    parser = argparse.ArgumentParser(description="Check your Lab 0002 tokenizer by milestone")
    parser.add_argument("--milestone", choices=["1", "2", "3", "4", "all"], default="all")
    args = parser.parse_args()

    import tokenizer as student

    checks = {
        "1": lambda: check_m1(student),
        "2": lambda: check_m2(student),
        "3": lambda: check_m3(student),
        "4": lambda: check_m4(student),
    }
    selected = list(checks) if args.milestone == "all" else [args.milestone]
    for milestone in selected:
        checks[milestone]()
        print(f"M{milestone} passed")


if __name__ == "__main__":
    main()
