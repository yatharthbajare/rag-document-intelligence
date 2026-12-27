"""Turn PDF, markdown and HTML files into one flat list of blocks with headings and pages."""

from __future__ import annotations

import io
import re
from collections import Counter
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, NavigableString, Tag
from markdown_it import MarkdownIt
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from .models import Block, FileType

EXTENSIONS: dict[str, FileType] = {
    "pdf": "pdf",
    "md": "markdown",
    "markdown": "markdown",
    "html": "html",
    "htm": "html",
}
HEADINGS = {f"h{n}": n for n in range(1, 7)}
SKIPPED_TAGS = ("script", "style", "nav", "noscript", "template", "svg", "iframe", "form")
NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+\S")
APPENDIX = re.compile(r"^(Appendix\s+[A-Z]\b|[A-Z](?:\.\d+)+\s)")


class ParseError(ValueError):
    """The file can't be read. The message is written for the person who uploaded it."""


@dataclass
class Parsed:
    title: str
    file_type: FileType
    blocks: list[Block]
    pages: int | None = None


@dataclass
class SectionStack:
    """Tracks the heading path.

    Real documents get heading levels wrong (an h4 numbered "6.3" next to an h3 numbered "6.2"),
    so a number in the heading outranks its level.
    """

    stack: list[tuple[int, str]] = field(default_factory=list)
    anchor: tuple[int, int] = (1, 1)  # (level, depth) of the last numbered heading

    def push(self, title: str, level: int) -> None:
        if match := NUMBERED.match(title):
            depth = match[1].rstrip(".").count(".") + 1
            self.anchor = (level, depth)
        elif match := APPENDIX.match(title):
            depth = match[1].count(".") + 1
            self.anchor = (level, depth)
        else:
            depth = max(1, self.anchor[1] + level - self.anchor[0])
        self.stack = [entry for entry in self.stack if entry[0] < depth] + [(depth, title)]

    @property
    def path(self) -> list[str]:
        return [title for _, title in self.stack]


def parse(filename: str, data: bytes) -> Parsed:
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    file_type = EXTENSIONS.get(extension)
    if file_type is None:
        raise ParseError("Sidenote reads PDF, markdown (.md) and HTML files.")
    fallback = re.sub(r"[-_]+", " ", filename.rsplit(".", 1)[0]).strip() or filename
    if file_type == "pdf":
        parsed = _parse_pdf(data, fallback)
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ParseError(
                "This file isn't UTF-8 text. Save it as UTF-8 and try again."
            ) from None
        if file_type == "markdown":
            text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)
            text = MarkdownIt("commonmark", {"html": True}).enable("table").render(text)
        parsed = _parse_html(text, fallback, file_type)
    if not parsed.blocks:
        hint = " Scanned PDFs need OCR first." if file_type == "pdf" else ""
        raise ParseError(f"No text found in this file.{hint}")
    return parsed


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# HTML and markdown -----------------------------------------------------------------------------


def _parse_html(html: str, fallback: str, file_type: FileType) -> Parsed:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(SKIPPED_TAGS):
        tag.decompose()
    h1s = [_squash(h.get_text(" ")) for h in soup.find_all("h1")]
    title = h1s[0] if len(h1s) == 1 else ""
    if not title and soup.title:
        title = _squash(soup.title.get_text())
    title = title or fallback
    for tag in soup(["title", "head"]):
        tag.decompose()

    blocks: list[Block] = []
    sections = SectionStack()
    loose: list[str] = []

    def emit(text: str) -> None:
        if text:
            blocks.append(Block(text=text, section=sections.path))

    def flush() -> None:
        emit(_squash("".join(loose)))
        loose.clear()

    def walk(node: Tag) -> None:
        for child in node.children:
            if type(child) is NavigableString:
                loose.append(str(child))
            elif not isinstance(child, Tag):
                continue
            elif child.name in HEADINGS:
                flush()
                heading = _squash(child.get_text(" "))
                if heading and heading != title:
                    sections.push(heading, HEADINGS[child.name])
            elif child.name in ("ul", "ol"):
                flush()
                emit(_list_text(child))
            elif child.name == "table":
                flush()
                emit(_table_text(child))
            elif child.name == "pre":
                flush()
                emit(child.get_text().strip())
            elif child.name in ("p", "blockquote", "dt", "dd", "figcaption"):
                flush()
                if child.find(["ul", "ol", "table", "pre"]):
                    walk(child)
                    flush()
                else:
                    emit(_squash(child.get_text()))
            elif child.name == "br":
                loose.append(" ")
            elif child.name in (
                "a",
                "span",
                "b",
                "i",
                "em",
                "strong",
                "code",
                "sup",
                "sub",
                "small",
            ):
                loose.append(child.get_text())
            else:
                flush()
                walk(child)
                flush()

    walk(soup)
    flush()
    return Parsed(title=title, file_type=file_type, blocks=blocks)


def _list_text(node: Tag, depth: int = 0) -> str:
    lines = []
    for child in node.find_all(True, recursive=False):
        if child.name in ("ul", "ol"):  # Invalid but common: a list placed directly in a list.
            lines.append(_list_text(child, depth + 1))
            continue
        nested = [n.extract() for n in child.find_all(["ul", "ol"]) if _owner(n) is child]
        lines.append("  " * depth + "- " + _squash(child.get_text(" ")))
        lines += [_list_text(n, depth + 1) for n in nested]
    return "\n".join(line for line in lines if line.strip(" -"))


def _owner(node: Tag) -> Tag | None:
    """The item a nested list belongs to, or None if it sits inside a deeper list."""
    for parent in node.parents:
        if parent.name in ("ul", "ol"):
            return None
        if parent.name == "li":
            return parent
    return None


def _table_text(node: Tag) -> str:
    rows = []
    for row in node.find_all("tr"):
        cells = [_squash(cell.get_text(" ")) for cell in row.find_all(["td", "th"])]
        if any(cells):
            rows.append(" | ".join(cell for cell in cells if cell))
    return "\n".join(rows)


# PDF -------------------------------------------------------------------------------------------


def _parse_pdf(data: bytes, fallback: str) -> Parsed:
    if not data.lstrip()[:5] == b"%PDF-":
        raise ParseError("This file has a .pdf name but isn't a PDF.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ParseError("This PDF is password protected. Remove the password and try again.")
        pages = [page.extract_text() or "" for page in reader.pages]
        headings = _outline(reader)
        title = _squash((reader.metadata.title if reader.metadata else "") or "") or fallback
    except ParseError:
        raise
    except (PyPdfError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
        raise ParseError("This PDF is damaged and can't be read.") from error

    lines_by_page = [[_squash(line) for line in page.splitlines()] for page in pages]
    furniture = _running_lines(lines_by_page)
    lengths = sorted(len(line) for lines in lines_by_page for line in lines if len(line) > 20)
    full_line = lengths[int(len(lengths) * 0.8)] if lengths else 80

    blocks: list[Block] = []
    sections = SectionStack()
    buffer: list[str] = []
    started_on = 1

    def flush() -> None:
        if text := _unwrap(buffer):
            blocks.append(Block(text=text, section=sections.path, page=started_on))
        buffer.clear()

    for number, lines in enumerate(lines_by_page, start=1):
        position = 0
        while position < len(lines):
            line = lines[position]
            if not line or _page_key(line) in furniture:
                position += 1
                continue
            heading, level, used = _match_heading(lines, position, headings.get(number, {}))
            if heading:
                flush()
                if heading != title:
                    sections.push(heading, level)
                position += used
                continue
            bullet = re.match(r"^[•●▪◦‣-]\s*", line)
            if bullet and line[bullet.end() :]:
                line = "- " + line[bullet.end() :]
            if not buffer:
                started_on = number
            buffer.append(line)
            # A sentence that ends well short of the margin ends its paragraph.
            if line[-1] in ".:?!" and len(line) < full_line * 0.85 and not line.startswith("- "):
                flush()
            position += 1
    flush()
    return Parsed(title=title, file_type="pdf", blocks=blocks, pages=len(pages))


def _outline(reader: PdfReader) -> dict[int, dict[str, int]]:
    """Bookmarks as {page number: {title: level}}. Many PDFs have none."""
    found: dict[int, dict[str, int]] = {}

    def walk(items: list, level: int) -> None:
        for item in items:
            if isinstance(item, list):
                walk(item, level + 1)
            elif item.title and (page := reader.get_destination_page_number(item)) is not None:
                found.setdefault(page + 1, {})[_squash(item.title)] = level

    try:
        walk(reader.outline, 1)
    except (PyPdfError, ValueError, KeyError, TypeError, AttributeError):
        return {}  # A broken outline shouldn't cost us the text.
    return found


def _match_heading(
    lines: list[str], position: int, bookmarks: dict[str, int]
) -> tuple[str | None, int, int]:
    """Match a bookmark on this page, which may wrap on to a second or third line."""
    if bookmarks:
        by_letters = {re.sub(r"\s", "", name): name for name in bookmarks}
        for used in (1, 2, 3):
            # Compared without spaces, because wrapping can break a word at its hyphen.
            candidate = re.sub(r"\s", "", "".join(lines[position : position + used]))
            if name := by_letters.get(candidate):
                return name, bookmarks[name], used
        return None, 0, 0
    # No bookmarks here: accept short lines numbered like "4.2 Payment terms".
    line = lines[position]
    match = re.match(r"^(\d{1,2}(?:\.\d{1,2}){0,4})\.?\s+[A-Z]", line)
    if match and len(line) < 90 and line[-1] not in ".,;:?!":
        return line, match[1].count(".") + 1, 1
    return None, 0, 0


def _page_key(line: str) -> str:
    return re.sub(r"\d+", "#", line)


def _running_lines(pages: list[list[str]]) -> set[str]:
    """Headers, footers and page numbers: edge lines that repeat on most pages."""
    if len(pages) < 4:
        return set()
    counts: Counter[str] = Counter()
    for lines in pages:
        kept = [line for line in lines if line]
        counts.update({_page_key(line) for line in kept[:2] + kept[-2:]})
    return {line for line, count in counts.items() if count > len(pages) / 2}


def _unwrap(lines: list[str]) -> str:
    text = ""
    for line in lines:
        if not text:
            text = line
        elif line.startswith("- "):
            text += "\n" + line
        elif re.search(r"[a-z]-$", text) and line[0].islower():
            text = text[:-1] + line
        else:
            text += " " + line
    return text.strip()
