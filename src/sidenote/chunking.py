"""Hybrid chunking: split where the author did, then by size only where a section is too long.

Fixed-size windows cut rules in half and glue unrelated sections together. Here a passage never
crosses a heading, small neighbouring blocks in the same section are packed together, and only a
block longer than the limit falls through to a recursive character split.
"""

from __future__ import annotations

import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .models import Block, Passage

_ABBREVIATION = re.compile(
    r"(?:\b(?:e\.g|i\.e|etc|vs|cf|Sec|Fig|No|Dr|Mr|Ms|Inc|Ltd|U\.S)|\b[A-Z])\.$"
)


def chunk(blocks: list[Block], document_id: str, title: str, max_chars: int) -> list[Passage]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars,
        chunk_overlap=0,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        keep_separator="end",
    )
    passages: list[Passage] = []
    group: list[Block] = []

    def close() -> None:
        if not group:
            return
        text = "\n\n".join(block.text for block in group)
        ordinal = len(passages)
        passages.append(
            Passage(
                id=f"{document_id}-{ordinal:04d}",
                document_id=document_id,
                title=title,
                ordinal=ordinal,
                text=text,
                section=group[0].section,
                page_start=group[0].page,
                page_end=group[-1].page,
            )
        )
        group.clear()

    for block in blocks:
        for piece in splitter.split_text(block.text):
            size = sum(len(b.text) + 2 for b in group)
            if group and (group[0].section != block.section or size + len(piece) > max_chars):
                close()
            group.append(block.model_copy(update={"text": piece.strip()}))
    close()
    return passages


def sentences(text: str) -> list[str]:
    """Split into sentences, keeping list items and table rows whole."""
    result: list[str] = []
    for line in text.split("\n"):
        start = 0
        for match in re.finditer(r"[.!?][\"”')\]]*\s+(?=[\"“'(\[]?[A-Z0-9])", line):
            candidate = line[start : match.end()].strip()
            if _ABBREVIATION.search(candidate):
                continue
            result.append(candidate)
            start = match.end()
        result.append(line[start:].strip())
    return [sentence for sentence in result if sentence]
