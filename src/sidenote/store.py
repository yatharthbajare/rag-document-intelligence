"""Documents, passages and the audit log in SQLite. Vectors live in Chroma (see retrieval.py)."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .models import Answer, Document, Passage

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    added_at TEXT NOT NULL,
    body TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS passages (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    body TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS passages_by_document ON passages(document_id, ordinal);
CREATE TABLE IF NOT EXISTS answers (
    id TEXT PRIMARY KEY,
    asked_at TEXT NOT NULL,
    body TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS answers_by_time ON answers(asked_at);
"""


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.RLock()
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.executescript(SCHEMA)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock, self._db:
            yield self._db

    def _bodies(self, sql: str, *args: object) -> list[str]:
        with self._lock:
            return [row[0] for row in self._db.execute(sql, args)]

    def add_document(self, document: Document, passages: list[Passage]) -> None:
        with self._transaction() as db:
            db.execute(
                "INSERT INTO documents VALUES (?, ?, ?)",
                (document.id, document.added_at, document.model_dump_json()),
            )
            db.executemany(
                "INSERT INTO passages VALUES (?, ?, ?, ?)",
                [(p.id, p.document_id, p.ordinal, p.model_dump_json()) for p in passages],
            )

    def delete_document(self, document_id: str) -> None:
        with self._transaction() as db:
            db.execute("DELETE FROM documents WHERE id = ?", (document_id,))

    def documents(self) -> list[Document]:
        rows = self._bodies("SELECT body FROM documents ORDER BY added_at, id")
        return [Document.model_validate_json(row) for row in rows]

    def document(self, document_id: str) -> Document | None:
        rows = self._bodies("SELECT body FROM documents WHERE id = ?", document_id)
        return Document.model_validate_json(rows[0]) if rows else None

    def passages(self, document_id: str | None = None) -> list[Passage]:
        if document_id is None:
            rows = self._bodies("SELECT body FROM passages ORDER BY document_id, ordinal")
        else:
            rows = self._bodies(
                "SELECT body FROM passages WHERE document_id = ? ORDER BY ordinal", document_id
            )
        return [Passage.model_validate_json(row) for row in rows]

    def record(self, answer: Answer) -> None:
        with self._transaction() as db:
            db.execute(
                "INSERT INTO answers VALUES (?, ?, ?)",
                (answer.id, answer.asked_at, answer.model_dump_json()),
            )

    def answers(self, limit: int, offset: int = 0) -> list[Answer]:
        rows = self._bodies(
            "SELECT body FROM answers ORDER BY asked_at DESC LIMIT ? OFFSET ?", limit, offset
        )
        return [Answer.model_validate_json(row) for row in rows]

    def answer(self, answer_id: str) -> Answer | None:
        rows = self._bodies("SELECT body FROM answers WHERE id = ?", answer_id)
        return Answer.model_validate_json(rows[0]) if rows else None

    def close(self) -> None:
        with self._lock:
            self._db.close()
