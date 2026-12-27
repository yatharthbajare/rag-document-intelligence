"""Measure each stage of retrieval against a plain vector-search baseline.

    python eval/run.py            # prints the tables and writes eval/results.json
    python eval/run.py --verbose  # also lists the misses

Baseline: the usual tutorial pipeline. Same documents, same text extraction, same embedding model,
fixed windows of 1,000 characters with 200 overlap, cosine search and nothing else.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
from questions import ANSWERABLE, UNANSWERABLE

from sidenote.config import Settings
from sidenote.models import Retrieved
from sidenote.parsing import parse
from sidenote.service import create_service

HERE = Path(__file__).parent
DEPTH = 10


def normal(text: str) -> str:
    return re.sub(r"[\W_]+", " ", text.replace("’", "'")).lower().strip()


def contains(text: str, spans: list[str]) -> bool:
    return any(normal(span) in normal(text) for span in spans)


def fixed_windows(text: str, size: int = 1000, overlap: int = 200) -> list[str]:
    return [text[i : i + size] for i in range(0, max(1, len(text) - overlap), size - overlap)]


def measure(search: Callable[[str], list[str]], questions: list) -> dict:
    ranks = []
    for question, spans in questions:
        texts = search(question)[:DEPTH]
        ranks.append(next((i for i, t in enumerate(texts, 1) if contains(t, spans)), None))
    found = [rank for rank in ranks if rank]
    return {
        "hit@1": sum(r == 1 for r in found),
        "hit@3": sum(r <= 3 for r in found),
        "hit@6": sum(r <= 6 for r in found),
        "mrr@10": round(sum(1 / r for r in found) / len(ranks), 3),
        "ranks": ranks,
    }


def main() -> None:
    verbose = "--verbose" in sys.argv
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        settings = Settings(_env_file=None, data_dir=tmp, llm="")
        service = create_service(settings)
        service.add_samples()
        passages = service.store.passages()
        ids = {d.id for d in service.store.documents()}
        embed = service.retriever._vectors.embeddings

        for question, spans in ANSWERABLE:
            if not any(contains(p.text, spans) for p in passages):
                sys.exit(f"No passage contains the answer to: {question}")

        def dense(texts: list[str]) -> Callable[[str], list[str]]:
            matrix = np.array(embed.embed_documents(texts))
            return lambda q: [texts[i] for i in np.argsort(-(matrix @ embed.embed_query(q)))]

        windows = []
        for path in sorted(settings.samples_dir.iterdir()):
            if path.stem.lower() == "readme":
                continue
            parsed, last, parts = parse(path.name, path.read_bytes()), None, []
            for block in parsed.blocks:
                if block.section != last and block.section:
                    parts.append(block.section[-1])
                last = block.section
                parts.append(block.text)
            windows += fixed_windows("\n\n".join(parts))

        def retrieve(question: str) -> list[Retrieved]:
            return service.retriever.search(
                question,
                top_k=30,
                dense_candidates=settings.dense_candidates,
                keyword_candidates=settings.keyword_candidates,
                document_ids=ids,
            )

        cache = {q: retrieve(q) for q in [q for q, _ in ANSWERABLE] + UNANSWERABLE}

        def reranked(question: str) -> list[str]:
            return [r.passage.text for r in sorted(cache[question], key=lambda r: r.rerank_rank)]

        def full(question: str) -> list[str]:
            return [r.passage.text for r in cache[question]]

        systems = {
            "Baseline: fixed windows, vector search": dense(windows),
            "Structured passages, vector search": dense([p.text for p in passages]),
            "+ title and headings embedded": dense([p.context for p in passages]),
            "+ keyword search, cross-encoder order": reranked,
            "+ fused with vector order (Sidenote)": full,
        }
        tuning, held_out = ANSWERABLE[::2], ANSWERABLE[1::2]
        report: dict = {"passages": len(passages), "windows": len(windows), "retrieval": {}}
        columns = [f"held-out half, n={len(held_out)}", f"all, n={len(ANSWERABLE)}"]
        print(" " * 45 + "".join(f"{c:>32}" for c in columns))
        print(" " * 45 + f"{'hit@1':>8}{'hit@3':>8}{'hit@6':>8}{'mrr@10':>8}" * 2)
        for name, search in systems.items():
            row = {"held_out": measure(search, held_out), "all": measure(search, ANSWERABLE)}
            report["retrieval"][name] = row
            cells = "".join(
                f"{m['hit@1']:>8}{m['hit@3']:>8}{m['hit@6']:>8}{m['mrr@10']:>8}"
                for m in row.values()
            )
            print(f"{name:45}{cells}")

        # Refusals. The threshold is a setting; this shows what each value would cost.
        def refused(questions: list[str], threshold: float) -> int:
            return sum(max(r.relevance for r in cache[q]) < threshold for q in questions)

        print("\nthreshold  refuses unanswerable (tuning)  refuses answerable (tuning)")
        for threshold in (0.02, 0.04, 0.08, 0.15, 0.3):
            no_answer = f"{refused(UNANSWERABLE[::2], threshold)}/{len(UNANSWERABLE[::2])}"
            answer = f"{refused([q for q, _ in tuning], threshold)}/{len(tuning)}"
            print(f"{threshold:<11}{no_answer:>10}{answer:>30}")
        threshold = settings.min_relevance
        correct = [
            contains(
                " ".join(c.quote for s in service.ask(q).statements for c in s.citations), spans
            )
            for q, spans in held_out
        ]
        report["answers"] = {
            "threshold": threshold,
            "held_out_unanswerable_refused": [
                refused(UNANSWERABLE[1::2], threshold),
                len(UNANSWERABLE[1::2]),
            ],
            "held_out_answerable_refused": [
                refused([q for q, _ in held_out], threshold),
                len(held_out),
            ],
            "held_out_extractive_answer_has_span": [sum(correct), len(correct)],
        }
        print(json.dumps(report["answers"], indent=2))
        if verbose:
            for (q, _), rank in zip(
                ANSWERABLE, report["retrieval"][name]["all"]["ranks"], strict=True
            ):
                if rank != 1:
                    print("rank", rank, round(max(r.relevance for r in cache[q]), 3), q)
            for q in UNANSWERABLE:
                print("unanswerable", round(max(r.relevance for r in cache[q]), 3), q)
            for (q, _), ok in zip(held_out, correct, strict=True):
                if not ok:
                    print("quote missed", q)
        (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        service.close()


if __name__ == "__main__":
    main()
