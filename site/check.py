import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, unquote, urljoin, urlsplit


SITE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SITE_DIR / "dist"
PREVIEW_BASE = "https://course.invalid/llm-engine-lab/"
GITHUB_BLOB = "/Anupam-Sing-h/llm-engine-lab/blob/main/"
STATIC_ASSET_TYPES = {".css", ".js", ".png", ".webp", ".jpg", ".jpeg", ".svg", ".woff2"}


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__(convert_charrefs=True)
        self.anchors = set()
        self.links = []
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attributes):
        source_link = "data-markdown-source" in dict(attributes)
        for key, value in attributes:
            if not value:
                continue
            if key == "id" or (tag == "a" and key == "name"):
                self.anchors.add(value)
            if key in {"href", "src"}:
                self.links.append((value, source_link))


def expected_files():
    """List the files intended for upload alongside the declared Markdown routes."""
    repo = SITE_DIR.parent
    sources = json.loads((SITE_DIR / "pages.json").read_text(encoding="utf-8"))
    expected = {str(PurePosixPath(source).with_suffix(".html")) for source in sources}
    expected.update({".nojekyll", "index.html", "course-build.json"})
    for folder in ("lessons", "reference", "assets"):
        extensions = STATIC_ASSET_TYPES if folder == "assets" else {".html"}
        expected.update(
            path.relative_to(repo).as_posix()
            for path in (repo / folder).iterdir()
            if path.is_file() and not path.name.startswith(".") and path.suffix in extensions
        )
    return expected


def site_target(page, link):
    resolved = urljoin(urljoin(PREVIEW_BASE, page), link)
    url = urlsplit(resolved)
    if url.netloc == "anupam-sing-h.github.io" and url.path.startswith("/llm-engine-lab/"):
        raise ValueError("course links must work in the preview")
    if url.netloc != "course.invalid":
        return None
    if not url.path.startswith("/llm-engine-lab/"):
        raise ValueError("link leaves the project path")
    target = unquote(url.path.removeprefix("/llm-engine-lab/"))
    if not target or target.endswith("/"):
        target += "index.html"
    return target, unquote(url.fragment)


def verify_site():
    files = {file.relative_to(OUTPUT_DIR).as_posix() for file in OUTPUT_DIR.rglob("*") if file.is_file()}
    expected = expected_files()
    differences = [(expected - files, "Missing output"), (files - expected, "Unexpected output")]
    errors = [f"{label}: {file}" for paths, label in differences for file in sorted(paths)]
    pages = {file: Page(OUTPUT_DIR / file) for file in sorted(files) if file.endswith(".html")}
    asset_versions = {
        file: hashlib.sha256((OUTPUT_DIR / file).read_bytes()).hexdigest()[:12]
        for file in files
        if PurePosixPath(file).suffix in {".css", ".js"}
    }
    paths = {page: set() for page in pages}
    checked_links = 0

    for name, page in pages.items():
        for link, source_link in page.links:
            url = urlsplit(link)
            if url.netloc == "github.com" and url.path.lower().startswith(GITHUB_BLOB.lower()):
                source = PurePosixPath(unquote(url.path[len(GITHUB_BLOB):]))
                if source.suffix == ".md" and str(source.with_suffix(".html")) in pages and not source_link:
                    errors.append(f"{name}: {link} (published Markdown must link to the course page)")
            try:
                destination = site_target(name, link)
            except ValueError as error:
                errors.append(f"{name}: {link} ({error})")
                continue
            if destination is None:
                continue
            target, anchor = destination
            checked_links += 1
            if target not in files:
                errors.append(f"{name}: {link} (missing file {target})")
            elif target in asset_versions and parse_qs(url.query).get("v") != [asset_versions[target]]:
                errors.append(f"{name}: {link} (asset URL must include the current version)")
            elif target in pages:
                paths[name].add(target)
                if anchor and anchor not in pages[target].anchors:
                    errors.append(f"{name}: {link} (missing section {anchor})")

    reachable = set()
    pending = ["index.html"] if "index.html" in paths else []
    while pending:
        page = pending.pop()
        if page not in reachable:
            reachable.add(page)
            pending.extend(paths[page] - reachable)

    errors.extend(f"Unreachable from course home: {page}" for page in sorted(pages.keys() - reachable))
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Verified {len(pages)} reachable pages and {checked_links} local links and asset references.")


if __name__ == "__main__":
    verify_site()
