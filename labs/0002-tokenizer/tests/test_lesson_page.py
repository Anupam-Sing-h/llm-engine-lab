"""Static smoke checks for the Lesson 0002 HTML page."""
from __future__ import annotations

import re
import unittest
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LESSON = ROOT / "lessons" / "0002-the-tokenizer.html"


class Collector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []
        self.scripts: list[str] = []
        self.styles: list[str] = []
        self.links: list[str] = []

    def handle_starttag(self, tag, attrs):
        data = dict(attrs)
        if "id" in data:
            self.ids.append(data["id"])
        if tag == "script" and "src" in data:
            self.scripts.append(data["src"])
        if tag == "link" and data.get("rel") == "stylesheet":
            self.styles.append(data["href"])
        if tag == "a" and "href" in data:
            self.links.append(data["href"])


class LessonPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.html = LESSON.read_text(encoding="utf-8")
        cls.collector = Collector()
        cls.collector.feed(cls.html)

    def test_widget_mount_points_exist(self) -> None:
        required = {"warmup", "byte-lab", "bpe-lab", "special-lab", "forensics",
                    "prefix-lab", "final-quiz", "tokenizer-stretch-quiz"}
        self.assertTrue(required.issubset(set(self.collector.ids)))

    def test_no_duplicate_static_ids(self) -> None:
        self.assertEqual(len(self.collector.ids), len(set(self.collector.ids)))

    def test_required_scripts_are_linked(self) -> None:
        required = {
            "../assets/dom.js",
            "../assets/bpe-core.js",
            "../assets/byte-lab.js",
            "../assets/bpe-playground.js",
            "../assets/prefix-lab.js",
            "../assets/special-token-core.js",
            "../assets/special-token-lab.js",
            "../assets/tokenizer-forensics.js",
            "../assets/quiz.js",
        }
        self.assertTrue(required.issubset(set(self.collector.scripts)))

    def test_local_links_and_assets_exist(self) -> None:
        for href in self.collector.scripts + self.collector.styles + self.collector.links:
            if href.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target = (LESSON.parent / href.split("#", 1)[0]).resolve()
            self.assertTrue(target.exists(), f"missing local target: {href}")

    def test_markdown_links_use_github_renderer(self) -> None:
        pages = [
            LESSON,
            ROOT / "lessons" / "0001-what-actually-happens-when-you-run-a-model.html",
            ROOT / "reference" / "tokenizer-cheatsheet.html",
        ]
        found = 0
        for page in pages:
            text = page.read_text(encoding="utf-8")
            for href in re.findall(r'href="([^"]+\.md)"', text):
                found += 1
                self.assertTrue(
                    href.startswith("https://github.com/Anupam-Sing-h/llm-engine-lab/blob/main/"),
                    f"Pages would serve raw Markdown for {page.name}: {href}",
                )
        self.assertGreater(found, 0, "expected documentation links")

    def test_quiz_answers_are_distributed_and_equal_length(self) -> None:
        matches = re.findall(r"options: \[([^\n]*)\],\n      correct: (\d+),", self.html)
        self.assertEqual(len(matches), 18)
        correct_positions = [int(correct) for _, correct in matches]
        self.assertGreater(len(set(correct_positions)), 1, "correct answers must not all be first")
        for options_text, correct in matches:
            options = re.findall(r'"([^"]*)"', options_text)
            self.assertEqual(len(options), 4)
            self.assertTrue(0 <= int(correct) < 4)
            lengths = [len(option.split()) for option in options]
            self.assertEqual(len(set(lengths)), 1, f"unequal option lengths: {options}")


if __name__ == "__main__":
    unittest.main()
