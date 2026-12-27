"""Write the files the browser demo needs next to its build.

    npm --prefix web run build:demo
    python scripts/build_demo.py web/dist-demo/demo

The demo has no server, so the sample library is parsed, split and embedded here. The visitor's
browser only embeds the question. It runs the same embedding model, quantized to 8 bits.
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer

from sidenote.chunking import chunk, sentences
from sidenote.config import Settings
from sidenote.models import Document
from sidenote.parsing import parse

ROOT = Path(__file__).resolve().parent.parent
MODEL_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "onnx/model_quantized.onnx",
]


def main(out: Path) -> None:
    settings = Settings(_env_file=None)
    out.mkdir(parents=True, exist_ok=True)
    documents, passages = [], []
    for path in sorted((ROOT / "samples").iterdir()):
        if path.stem.lower() == "readme":
            continue
        data = path.read_bytes()
        parsed = parse(path.name, data)
        found = chunk(parsed.blocks, path.stem, parsed.title, settings.chunk_chars)
        passages += found
        documents.append(
            Document(
                id=path.stem,
                title=parsed.title,
                filename=path.name,
                file_type=parsed.file_type,
                pages=parsed.pages,
                passages=len(found),
                size_bytes=len(data),
                added_at=datetime.now(UTC).isoformat(timespec="seconds"),
            )
        )
    quotes = [
        (index, sentence)
        for index, passage in enumerate(passages)
        for sentence in sentences(passage.text)
        if len(sentence.split()) >= 5 and not sentence.endswith(":")
    ]
    model = SentenceTransformer(settings.embedding_model)
    texts = [p.context for p in passages] + [sentence for _, sentence in quotes]
    vectors = model.encode(texts, normalize_embeddings=True, batch_size=16)
    # One byte per value. Rows are passages, then quotes, in the order they have in library.json.
    np.round(vectors * 127).astype(np.int8).tofile(out / "vectors.bin")
    library = {
        "model": settings.embedding_model,
        "queryPrefix": settings.query_prefix,
        "dimensions": int(vectors.shape[1]),
        "documents": [d.model_dump() for d in documents],
        "passages": [p.model_dump() for p in passages],
        "quotes": quotes,
    }
    (out / "library.json").write_text(json.dumps(library, ensure_ascii=False))

    source = Path(snapshot_download(settings.embedding_model, allow_patterns=MODEL_FILES))
    for name in MODEL_FILES:
        target = out / "models" / settings.embedding_model / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
