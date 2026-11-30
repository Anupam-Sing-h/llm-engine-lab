#!/usr/bin/env python3
"""Run the Lesson 0002 security/mobile/accessibility smoke test in Edge or Chrome.

This is intentionally separate from the default unittest suite because it needs
an installed browser. Run from the repo root:
    py -3 labs/0002-tokenizer/tests/browser_smoke.py
"""
from __future__ import annotations

import html
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HARNESS = Path(__file__).with_name("browser-smoke.html")
BROWSERS = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
]


def main() -> None:
    browser = next((path for path in BROWSERS if path.exists()), None)
    if browser is None:
        raise SystemExit("Edge or Chrome not found; browser smoke test skipped")

    with tempfile.TemporaryDirectory(prefix="llm-engine-browser-") as tmp:
        profile = Path(tmp) / "profile"
        command = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--allow-file-access-from-files",
            "--window-size=390,844",
            f"--user-data-dir={profile}",
            "--dump-dom",
            HARNESS.resolve().as_uri(),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    if completed.returncode != 0:
        raise SystemExit(f"browser exited {completed.returncode}: {completed.stderr[-1000:]}")

    match = re.search(r'<pre id="smoke-results">(.*?)</pre>', completed.stdout, re.DOTALL)
    if not match:
        raise SystemExit("smoke results not found in browser DOM")
    results = json.loads(html.unescape(match.group(1)))
    print(json.dumps(results, indent=2))
    if results.get("status") != "PASS":
        raise SystemExit("browser smoke test failed")


if __name__ == "__main__":
    main()
