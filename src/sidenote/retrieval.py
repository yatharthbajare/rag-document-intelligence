"""Hybrid retrieval in three steps.

1. Dense search finds passages that mean the same thing as the question. Keyword search adds the
   ones that share its exact terms: clause numbers, product codes, names.
2. A cross-encoder reads the question and each candidate together and ranks them again.
3. The dense ranking and the cross-encoder ranking are fused. On the evaluation set the two make
   different mistakes, and the fusion beats either one alone (see eval/).
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document as LangChainDocument
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

from .models import Passage, Retrieved

# Scores (query, text) pairs from 0 to 1.
Scorer = Callable[[Sequence[tuple[str, str]]], list[float]]

_STOPWORDS = """
    a an and are as at be been but by can could did do does for from had has have how i if in
    into is it its me my of on or our shall should so than that the their them then there these
    they this to was we were what when where which who why will with would you your
"""
STOPWORDS = frozenset(_STOPWORDS.split())


def tokenize(text: str) -> list[str]:
    """Lowercase words, keeping dotted section numbers and hyphenated codes such as 800-63b."""
    words = re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", text.lower())
    return [_stem(word) for word in words if word not in STOPWORDS]


def _stem(word: str) -> str:
    """Fold plurals only. Heavier stemming hurts exact lookups of codes and clause names."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def fuse(rankings: Iterable[Sequence[str]], k: int = 10) -> list[str]:
    """Reciprocal rank fusion. Uses ranks only, so the two score scales never need calibrating."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0.0) + 1 / (k + rank)
    return sorted(scores, key=lambda key: -scores[key])


class Retriever:
    def __init__(self, path: Path, embeddings: Embeddings, scorer: Scorer) -> None:
        client = chromadb.PersistentClient(str(path), ChromaSettings(anonymized_telemetry=False))
        self._vectors = Chroma(
            client=client,
            collection_name="passages",
            embedding_function=embeddings,
            collection_metadata={"hnsw:space": "cosine"},
        )
        self._scorer = scorer
        self._lock = threading.RLock()
        self._passages: dict[str, Passage] = {}
        self._keyword_ids: list[str] = []
        self._bm25: BM25Okapi | None = None

    def load(self, passages: list[Passage]) -> None:
        """Rebuild the keyword index, which is held in memory, from the stored passages."""
        ids = [p.id for p in passages]
        bm25 = BM25Okapi([tokenize(p.context) for p in passages]) if passages else None
        with self._lock:
            self._passages = {p.id: p for p in passages}
            self._keyword_ids, self._bm25 = ids, bm25

    def add_vectors(self, passages: list[Passage], file_type: str) -> None:
        documents = [
            LangChainDocument(
                page_content=p.context,
                metadata={"document_id": p.document_id, "file_type": file_type},
            )
            for p in passages
        ]
        for start in range(0, len(documents), 128):
            batch = documents[start : start + 128]
            ids = [p.id for p in passages[start : start + 128]]
            self._vectors.add_documents(batch, ids=ids)

    def delete_vectors(self, document_id: str) -> None:
        self._vectors.delete(where={"document_id": document_id})

    def search(
        self,
        query: str,
        *,
        top_k: int,
        dense_candidates: int,
        keyword_candidates: int,
        document_ids: set[str],
    ) -> list[Retrieved]:
        """Search inside `document_ids` only. Filters apply before ranking, not after."""
        with self._lock:
            passages, keyword_ids, bm25 = self._passages, self._keyword_ids, self._bm25
        if bm25 is None or not document_ids:
            return []

        hits = self._vectors.similarity_search(
            query, k=dense_candidates, filter={"document_id": {"$in": sorted(document_ids)}}
        )
        dense = [hit.id for hit in hits if hit.id in passages]

        scored = zip(bm25.get_scores(tokenize(query)), keyword_ids, strict=True)
        matching = [
            (score, key)
            for score, key in scored
            if score > 0 and passages[key].document_id in document_ids
        ]
        keyword = [key for _, key in sorted(matching, key=lambda m: -m[0])[:keyword_candidates]]

        candidates = list(dict.fromkeys(dense + keyword))
        scores = self._scorer([(query, passages[key].context) for key in candidates])
        relevance = dict(zip(candidates, scores, strict=True))
        reranked = sorted(candidates, key=lambda key: -relevance[key])
        return [
            Retrieved(
                passage=passages[key],
                relevance=round(relevance[key], 4),
                dense_rank=dense.index(key) + 1 if key in dense else None,
                keyword_rank=keyword.index(key) + 1 if key in keyword else None,
                rerank_rank=reranked.index(key) + 1,
            )
            for key in fuse([reranked, dense])[:top_k]
        ]
