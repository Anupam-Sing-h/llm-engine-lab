"""Static smoke checks for the Lesson 0002 HTML page."""
from __future__ import annotations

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
        required = {"warmup", "byte-lab", "bpe-lab", "special-lab", "forensics", "final-quiz"}
        self.assertTrue(required.issubset(set(self.collector.ids)))

    def test_no_duplicate_static_ids(self) -> None:
        self.assertEqual(len(self.collector.ids), len(set(self.collector.ids)))

    def test_required_scripts_are_linked(self) -> None:
        required = {
            "../assets/dom.js",
            "../assets/bpe-core.js",
            "../assets/byte-lab.js",
            "../assets/bpe-playground.js",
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


if __name__ == "__main__":
    unittest.main()
