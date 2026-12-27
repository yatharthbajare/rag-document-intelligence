"""Rebuild samples/ from a checkout of github.com/usnistgov/800-63-3.

The four volumes are written in three formats on purpose, so the sample library
exercises every parser: 63-3 and 63C as markdown, 63A as HTML, 63B as PDF.

    python scripts/build_sample_library.py path/to/800-63-3
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt

OUT = Path(__file__).resolve().parent.parent / "samples"
VOLUMES = {
    "sp800-63-3": ("Digital Identity Guidelines (SP 800-63-3)", "md"),
    "sp800-63a": ("Enrollment and Identity Proofing (SP 800-63A)", "html"),
    "sp800-63b": ("Authentication and Lifecycle Management (SP 800-63B)", "pdf"),
    "sp800-63c": ("Federation and Assertions (SP 800-63C)", "md"),
}
# Covers, change logs, bibliographies and the shared glossary include add noise, not content.
SKIP = ("cover", "errata", "references", "sec10_references", "sec8_references")


def clean(md: str) -> str:
    md = re.sub(r"<a [^>]*>\s*</a>", "", md)
    md = re.sub(r"</?a\b[^>]*>", "", md)
    md = re.sub(r"<img[^>]*>", "", md)
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)(\{[^}]*\})?", "", md)
    md = re.sub(r"\[\[([^\]]+)\]\]\([^)]*\)", r"[\1]", md)
    md = re.sub(r"\[([^\]]+)\]\(#[^)]*\)", r"\1", md)
    md = re.sub(r"\{:[^}]*\}|\{%[^%]*%\}", "", md)
    md = re.sub(r"</?(div|center)\b[^>]*>", "", md)
    # Indented raw HTML would otherwise be read as a code block.
    md = re.sub(r"^[ \t]+(?=</?(?:ol|ul|li|p|table|tr|td|th|br)\b)", "", md, flags=re.M)
    md = re.sub(r"(?<![*\w])\*(\w[^*\n]*)\*(?!\*)", r"\1", md)
    md = re.sub(r"^(#{1,6})\s+", r"\1 ", md, flags=re.M)
    return re.sub(r"\n{3,}", "\n\n", md).strip()


def assemble(root: Path, volume: str) -> str:
    parts = []
    for name in re.findall(r"include_relative (\S+)", (root / f"{volume}.md").read_text()):
        if Path(name).stem not in SKIP:
            parts.append(clean((root / name).read_text()))
    return "\n\n".join(parts)


def to_html(title: str, md: str) -> str:
    body = MarkdownIt("commonmark", {"html": True}).enable("table").render(md)
    body = str(BeautifulSoup(body, "html.parser"))
    style = (
        "body{font:11pt/1.5 Georgia,serif}h1,h2,h3,h4,h5{font-family:Arial,sans-serif}"
        "td,th{border:1px solid #999;padding:4px;vertical-align:top}table{border-collapse:collapse}"
    )
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>'
        f"<style>{style}</style></head><body><h1>{title}</h1>\n{body}</body></html>"
    )


def main(root: Path) -> None:
    OUT.mkdir(exist_ok=True)
    for volume, (title, kind) in VOLUMES.items():
        md, target = assemble(root, volume), OUT / f"{volume}.{kind}"
        if kind == "md":
            target.write_text(f"# {title}\n\n{md}\n")
        elif kind == "html":
            target.write_text(to_html(title, md))
        else:
            with tempfile.TemporaryDirectory() as tmp:
                page = Path(tmp) / "in.html"
                page.write_text(to_html(title, md))
                subprocess.run(
                    ["google-chrome", "--headless", "--no-sandbox", "--no-pdf-header-footer",
                     "--generate-pdf-document-outline", f"--print-to-pdf={target}", page.as_uri()],
                    check=True, capture_output=True,
                )  # fmt: skip
        print(target.name, target.stat().st_size)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
