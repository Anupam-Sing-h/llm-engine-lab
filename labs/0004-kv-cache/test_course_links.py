import re
import unittest
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[2]
PAGES = "https://anupam-sing-h.github.io/llm-engine-lab/"
GITHUB = "https://github.com/Anupam-Sing-h/llm-engine-lab/blob/main/"
MARKDOWN_LINK = re.compile(r"\]\(([^)\s]+)\)")
HTML_LINK = re.compile(r'''\bhref=["']([^"']+)["']''')


class CourseLinksTests(unittest.TestCase):
    def test_syllabus_links_to_rendered_html(self):
        chapters = [ROOT / "README.md", *ROOT.glob("phase-*/*.md")]
        self.check_renderer(chapters, MARKDOWN_LINK, ".html", PAGES)

    def test_course_pages_link_to_rendered_markdown(self):
        pages = [ROOT / "index.html", *ROOT.glob("lessons/*.html"), *ROOT.glob("reference/*.html")]
        self.check_renderer(pages, HTML_LINK, ".md", GITHUB)

    def check_renderer(self, sources, pattern, extension, renderer):
        for source in sources:
            for href in pattern.findall(source.read_text(encoding="utf-8")):
                link = urlsplit(href)
                if not link.path.endswith(extension):
                    continue
                local = not link.netloc or link.netloc == "anupam-sing-h.github.io"
                course_repo = link.path.startswith("/Anupam-Sing-h/llm-engine-lab/")
                if not local and not course_repo:
                    continue
                with self.subTest(source=source.relative_to(ROOT), href=href):
                    self.assertTrue(href.startswith(renderer), f"Use the rendered course link for {href}")
                    repo_path = urlsplit(href[len(renderer):]).path
                    self.assertTrue((ROOT / repo_path).is_file(), f"Missing course file: {repo_path}")
