"""Regression tests: every learner milestone must accept the reference tokenizer."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REFERENCE_DIR = ROOT / "labs" / "0002-tokenizer" / "reference"
CHECKER_PATH = ROOT / "labs" / "0002-tokenizer" / "work" / "check_your_work.py"
sys.path.insert(0, str(REFERENCE_DIR))

import tiny_bpe as reference  # noqa: E402

spec = importlib.util.spec_from_file_location("lesson2_checker", CHECKER_PATH)
checker = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(checker)


class MilestoneCheckerTests(unittest.TestCase):
    def test_m1_accepts_reference(self) -> None:
        checker.check_m1(reference)

    def test_m2_accepts_reference(self) -> None:
        checker.check_m2(reference)

    def test_m3_accepts_reference(self) -> None:
        checker.check_m3(reference)

    def test_m4_accepts_reference(self) -> None:
        checker.check_m4(reference)


if __name__ == "__main__":
    unittest.main()
