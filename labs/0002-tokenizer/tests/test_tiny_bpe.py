"""Tests for the Lab 0002 reference tokenizer.

Run from the repo root:
    py -3 -m unittest discover -s labs/0002-tokenizer/tests -p "test_*.py"
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "labs" / "0002-tokenizer" / "reference"))

from tiny_bpe import BASE_VOCAB_SIZE, TinyBPE, get_pairs, merge_word, pretokenize  # noqa: E402


class TinyBPETests(unittest.TestCase):
    def test_pretokenize_keeps_boundaries(self):
        self.assertEqual(pretokenize("hello world"), ["hello", " ", "world"])
        self.assertEqual(pretokenize("2+2=4"), ["2", "+", "2", "=", "4"])

    def test_pair_and_merge_helpers(self):
        self.assertEqual(get_pairs([1, 2, 3]), {(1, 2), (2, 3)})
        self.assertEqual(merge_word([1, 2, 1, 2], 1, 2, 99), (99, 99))

    def test_zero_merge_roundtrip_unicode(self):
        model = TinyBPE.train("irrelevant", num_merges=0)
        for text in ["hello", "नमस्ते", "🙂", "e\u0301", "line one\nline two"]:
            ids = model.encode(text)
            self.assertEqual(ids, list(text.encode("utf-8")))
            self.assertEqual(model.decode(ids), text)

    def test_merge_rank_priority(self):
        id_to_bytes = [bytes([i]) for i in range(256)] + [b"ab", b"bc"]
        model = TinyBPE(merges=[(97, 98), (98, 99)], id_to_bytes=id_to_bytes)
        self.assertEqual(model.encode("abc"), [256, 99])
        self.assertEqual(model.decode([256, 99]), "abc")

    def test_overlapping_pair_merges_left_to_right(self):
        self.assertEqual(merge_word([1, 1, 1], 1, 1, 99), (99, 1))

    def test_empty_corpus_and_input(self):
        model = TinyBPE.train("", num_merges=20)
        self.assertEqual(model.merges, [])
        self.assertEqual(model.encode(""), [])
        self.assertEqual(model.decode([]), "")

    def test_incomplete_utf8_is_rejected(self):
        model = TinyBPE.train("anything", num_merges=0)
        with self.assertRaises(UnicodeDecodeError):
            model.decode([0xF0])  # one byte of a four-byte emoji

    def test_training_is_deterministic(self):
        corpus = "low lower lowest newest widest. " * 20
        a = TinyBPE.train(corpus, num_merges=30)
        b = TinyBPE.train(corpus, num_merges=30)
        self.assertEqual(a.merges, b.merges)
        self.assertEqual(a.id_to_bytes, b.id_to_bytes)

    def test_merges_do_not_cross_pretokenized_pieces(self):
        model = TinyBPE.train("hello world " * 30, num_merges=100)
        pieces = model.token_bytes(model.encode("hello world"))
        self.assertNotIn(b"hello world", pieces)
        self.assertEqual(model.decode(model.encode("hello world")), "hello world")

    def test_save_load_roundtrip(self):
        corpus = Path(ROOT / "labs" / "0002-tokenizer" / "corpus.txt").read_text(encoding="utf-8")
        model = TinyBPE.train(corpus, num_merges=60)
        text = "A tiny tokenizer learns useful pieces. नमस्ते 🙂"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenizer.json"
            model.save(path)
            loaded = TinyBPE.load(path)
        self.assertEqual(loaded.merges, model.merges)
        self.assertEqual(loaded.encode(text), model.encode(text))
        self.assertEqual(loaded.decode(loaded.encode(text)), text)

    def test_merges_compress_the_training_text(self):
        corpus = "the quick brown fox jumps over the lazy dog. " * 50
        model = TinyBPE.train(corpus, num_merges=80)
        ids = model.encode(corpus)
        self.assertLess(len(ids), len(corpus.encode("utf-8")))
        self.assertEqual(model.decode(ids), corpus)
        self.assertEqual(len(model.id_to_bytes), BASE_VOCAB_SIZE + len(model.merges))


if __name__ == "__main__":
    unittest.main()
