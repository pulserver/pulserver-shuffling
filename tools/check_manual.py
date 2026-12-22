"""Check a rendered manual and its repository-relative Markdown links."""

import argparse
import re
from pathlib import Path
from urllib.parse import urlparse

from pypdf import PdfReader


def check(source, pdf, version):
    """Validate PDF pagination, release fields and source links."""
    reader = PdfReader(pdf)
    assert 1 <= len(reader.pages) <= 8, "manual should remain a short booklet"
    text = "\n".join(page.extract_text() for page in reader.pages)
    assert f"Release {version.removeprefix('v')}" in text
    assert "{{" not in text and "\ufffd" not in text
    assert all(len(page.extract_text().split()) >= 30 for page in reader.pages), "near-empty manual page"
    for link in re.findall(r"\]\(([^)]+)\)", source.read_text(encoding="utf-8")):
        parsed = urlparse(link)
        if not parsed.scheme and parsed.path:
            assert (source.parent / parsed.path).exists(), f"missing manual link: {link}"
    print(f"Validated {len(reader.pages)} PDF pages and manual links")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    check(args.source, args.pdf, args.version)
