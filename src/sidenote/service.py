"""The application itself, independent of HTTP."""

from __future__ import annotations

import hashlib
import logging
import threading
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from . import answering
from .chunking import chunk
from .config import Settings
from .models import Answer, Document, FileType, Passage, Retrieved
from .parsing import EXTENSIONS, parse
from .retrieval import Retriever, Scorer
from .store import Store

log = logging.getLogger(__name__)


class DuplicateDocument(ValueError):
    def __init__(self, document: Document) -> None:
        super().__init__(f"This file is already in the library as “{document.title}”.")


class UnknownDocument(LookupError):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class Sidenote:
    def __init__(
        self,
        settings: Settings,
        embeddings: Embeddings,
        scorer: Scorer,
        llm: BaseChatModel | None = None,
    ) -> None:
        self.settings = settings
        self.scorer = scorer
        self.llm = llm
        self.store = Store(settings.data_dir / "sidenote.db")
        self.retriever = Retriever(settings.data_dir / "chroma", embeddings, scorer)
        self.retriever.load(self.store.passages())
        self._write_lock = threading.Lock()

    # Library

    def add(self, filename: str, data: bytes) -> Document:
        document_id = hashlib.sha256(data).hexdigest()[:16]
        parsed = parse(filename, data)
        passages = chunk(parsed.blocks, document_id, parsed.title, self.settings.chunk_chars)
        with self._write_lock:
            if existing := self.store.document(document_id):
                raise DuplicateDocument(existing)
            document = Document(
                id=document_id,
                title=parsed.title,
                filename=filename,
                file_type=parsed.file_type,
                pages=parsed.pages,
                passages=len(passages),
                size_bytes=len(data),
                added_at=_now(),
            )
            # Vectors first. If this fails, nothing lists the document and a retry overwrites them.
            self.retriever.add_vectors(passages, parsed.file_type)
            self.store.add_document(document, passages)
            self.retriever.load(self.store.passages())
        return document

    def add_samples(self) -> list[Document]:
        added = []
        for path in sorted(self.settings.samples_dir.iterdir()):
            if path.suffix[1:] in EXTENSIONS and path.stem.lower() != "readme":
                try:
                    added.append(self.add(path.name, path.read_bytes()))
                except DuplicateDocument:
                    log.info("%s is already in the library", path.name)
        return added

    def delete(self, document_id: str) -> None:
        with self._write_lock:
            if self.store.document(document_id) is None:
                raise UnknownDocument(document_id)
            self.store.delete_document(document_id)
            self.retriever.load(self.store.passages())
            self.retriever.delete_vectors(document_id)

    def passages(self, document_id: str) -> list[Passage]:
        if self.store.document(document_id) is None:
            raise UnknownDocument(document_id)
        return self.store.passages(document_id)

    # Questions

    def search(
        self,
        question: str,
        document_ids: list[str] | None = None,
        file_types: list[FileType] | None = None,
        top_k: int | None = None,
    ) -> list[Retrieved]:
        allowed = {
            d.id
            for d in self.store.documents()
            if (document_ids is None or d.id in document_ids)
            and (file_types is None or d.file_type in file_types)
        }
        return self.retriever.search(
            question,
            top_k=top_k or self.settings.top_k,
            dense_candidates=self.settings.dense_candidates,
            keyword_candidates=self.settings.keyword_candidates,
            document_ids=allowed,
        )

    def ask(self, question: str, **filters: list | None) -> Answer:
        *_, (_, answer) = self.ask_stream(question, **filters)
        return answer

    def ask_stream(
        self, question: str, **filters: list | None
    ) -> Iterator[tuple[str, list[Retrieved] | str | Answer]]:
        """Yield ("sources", [...]), then ("text", "...") as it is written, then ("answer", ...)."""
        asked_at, started = _now(), time.perf_counter()
        sources = [
            s
            for s in self.search(question, **filters)
            if s.relevance >= self.settings.min_relevance
        ]
        retrieval_ms = round((time.perf_counter() - started) * 1000)
        yield "sources", sources

        statements = []
        if sources and self.llm:
            text = ""
            for piece in answering.stream_text(self.llm, question, sources):
                text += piece
                # Hold back anything that may still turn out to be the no-answer marker.
                if not answering.NO_ANSWER.startswith(text.strip()[: len(answering.NO_ANSWER)]):
                    yield "text", text
            statements = answering.verify(text, sources, self.scorer)
        elif sources:
            statements = answering.extract(question, sources, self.scorer)

        answer = Answer(
            id=uuid.uuid4().hex,
            asked_at=asked_at,
            question=question,
            answered=bool(statements),
            mode="generative" if self.llm else "extractive",
            model=self.settings.llm if self.llm else self.settings.reranker_model,
            statements=statements,
            sources=sources,
            retrieval_ms=retrieval_ms,
            total_ms=round((time.perf_counter() - started) * 1000),
        )
        self.store.record(answer)
        yield "answer", answer

    def close(self) -> None:
        self.store.close()


def create_service(settings: Settings) -> Sidenote:
    """Load the real models. Imports are local because torch takes seconds to import."""
    import torch
    from langchain_huggingface import HuggingFaceEmbeddings
    from sentence_transformers import CrossEncoder

    # Some checkpoints are stored as float16, which CPUs without native support run very slowly.
    full_precision = {"dtype": torch.float32}
    embeddings = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"model_kwargs": full_precision},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 8},
        query_encode_kwargs={
            "normalize_embeddings": True,
            "prompt": settings.query_prefix,
        },
    )
    reranker = CrossEncoder(settings.reranker_model, max_length=512, model_kwargs=full_precision)

    def scorer(pairs):
        if not pairs:
            return []
        scores = reranker.predict(list(pairs), activation_fn=torch.nn.Sigmoid(), batch_size=8)
        return [float(score) for score in scores]

    llm = None
    if settings.llm:
        from langchain.chat_models import init_chat_model

        llm = init_chat_model(settings.llm)
    return Sidenote(settings, embeddings, scorer, llm)
