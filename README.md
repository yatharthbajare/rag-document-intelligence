# Sidenote

A RAG document assistant that sets the exact passage beside every statement it makes.

Add PDF, markdown and HTML files, ask a question in plain language, and read the answer next to the
sections and pages it came from. It has a web workspace and a REST API, runs on one machine without
a GPU, and works with or without a language model.

**[Try the live demo](https://yatharthbajare.github.io/rag-document-intelligence/)**, with four NIST
publications already loaded. It runs entirely in your browser.

![An answer in the workspace, with each statement beside its source](docs/workspace.png)

## Run it

With Docker:

```sh
docker compose up --build
```

Without it (Python 3.11+ and Node 22+):

```sh
pip install -e ".[openai,anthropic]"
npm --prefix web ci && npm --prefix web run build
sidenote serve
```

Open http://localhost:8000, choose **Workspace**, then **Load the sample library**. The first start
without Docker downloads about 270 MB of models.

### Written answers

Out of the box, Sidenote quotes the sentences that best match the question. Connect a language model
and it writes an answer instead, with citations that are checked before you see the final version.
Copy `.env.example` to `.env` and set a model in LangChain's `provider:model` form:

```sh
SIDENOTE_LLM=openai:<model>
OPENAI_API_KEY=...
```

## Does the retrieval work?

On 24 held-out questions, the first passage Sidenote returns holds the answer 14 times, against 7 for
plain vector search. Across all 48 questions it is 25 against 16.

| | First passage | Top 3 | Top 6 | MRR@10 | First passage, all 48 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline: fixed windows, vector search | 7 | 11 | 15 | 0.399 | 16 |
| Passages that follow the document's structure | 11 | 15 | 18 | 0.569 | 23 |
| + title and headings embedded | 13 | 17 | 19 | 0.632 | 23 |
| + keyword search, cross-encoder order | 14 | 18 | 21 | 0.682 | 23 |
| + fused with the vector order (**Sidenote**) | 14 | 20 | 21 | 0.705 | 25 |

`python eval/run.py` reproduces this. The questions are in [`eval/questions.py`](eval/questions.py),
worded the way someone who hasn't read the standard would ask.

- **Baseline** is the usual tutorial pipeline: 1,000-character windows with 200 overlap, vector
  search only. It uses the same text extraction and the same embedding model.
- **Models and settings were chosen on the other 24 questions.** Several embedding and reranking
  models were compared there. The table shows questions that played no part in those choices.
- **It is a small test on one subject.** One question is about 4 percentage points. Treat it as
  evidence for the design, not a forecast for your documents.

Two results that are weaker, measured on the same held-out questions:

- **Without a language model**, the quoted sentences contain the answer for 13 of 24 questions. The
  right passage is usually there (21 of 24 in the top six), but picking the right sentence from it is
  what a language model is for. I haven't scored written answers yet, because results depend on the
  model you connect.
- **Refusing to answer** can't be left to the reranker. It turned away 1 of 8 questions that sound on
  topic but have no answer in the library, so the threshold only filters the clearly unrelated. The
  language model is told to decline when the sources don't cover the question.

## How it works

```
file ─ parse ─ passages ─┬─ vectors (Chroma) ──┐
                         └─ keywords (BM25) ───┤
question ──────────────────────────────────────┴─ candidates ─ rerank ─ fuse ─ answer ─ verify ─ log
```

| Step | What it does | Code |
| --- | --- | --- |
| Parse | Reads headings, lists, tables and pages. PDFs use bookmarks for sections, or numbered headings if there are none. Running headers are dropped. | [`parsing.py`](src/sidenote/parsing.py) |
| Chunk | Packs neighbouring blocks into passages that never cross a heading. Only oversized blocks are split by length. | [`chunking.py`](src/sidenote/chunking.py) |
| Retrieve | Embeds each passage with its title and headings. Takes candidates from vector and keyword search, reranks them with a cross-encoder, and fuses that order with the vector order. Filters by document or file type apply before ranking. | [`retrieval.py`](src/sidenote/retrieval.py) |
| Answer | Prompts the language model with numbered sources, or picks verbatim sentences without one. | [`answering.py`](src/sidenote/answering.py) |
| Verify | Drops citations to sources that don't exist. Finds the quote behind each remaining one, and flags weak matches and figures that aren't in the source. | [`answering.py`](src/sidenote/answering.py) |
| Log | Stores every answer with its passages, scores and the rank each step gave them. | [`store.py`](src/sidenote/store.py) |

## The live demo

The demo is a static site on GitHub Pages. `scripts/build_demo.py` parses and embeds the sample
library ahead of time, and the page runs the embedding model itself with ONNX Runtime, so there is no
server and no question leaves the visitor's device. The first question downloads about 40 MB.

It is a lighter version: vector search only, with no keyword search, reranker, uploads or language
model. Its quoted answers held up in the same test, containing the answer for 14 of the 24 held-out
questions. [`pages.yml`](.github/workflows/pages.yml) publishes it on every push to `main`.

## API

Interactive reference at `/api/docs`.

| Request | Purpose |
| --- | --- |
| `POST /api/documents` | Add a file (multipart field `file`) |
| `GET /api/documents` | List documents |
| `GET /api/documents/{id}/passages` | Read a document's passages |
| `DELETE /api/documents/{id}` | Remove a document |
| `POST /api/ask` | Ask a question |
| `POST /api/ask/stream` | The same, as server-sent events |
| `POST /api/search` | Ranked passages only |
| `GET /api/audit`, `GET /api/audit/{id}` | The answer log |

```sh
curl localhost:8000/api/ask -H 'Content-Type: application/json' \
  -d '{"question": "Does unlocking a phone count as a second factor?", "file_types": ["pdf"]}'
```

## Settings

Environment variables, or lines in `.env`. The full list is in [`config.py`](src/sidenote/config.py).

| Variable | Default | |
| --- | --- | --- |
| `SIDENOTE_LLM` | empty | `provider:model` for written answers |
| `SIDENOTE_API_KEY` | empty | Require this in the `X-API-Key` header |
| `SIDENOTE_READ_ONLY` | `false` | Public demo: no uploads or deletes, answer log hidden |
| `SIDENOTE_MAX_UPLOAD_MB` | `20` | |
| `SIDENOTE_EMBEDDING_MODEL` | `Snowflake/snowflake-arctic-embed-s` | Changing it means starting a new data folder |
| `SIDENOTE_RERANKER_MODEL` | `mixedbread-ai/mxbai-rerank-xsmall-v1` | |
| `SIDENOTE_DATA_DIR` | `data` | Vectors, documents and the answer log |

## Limits

- Scanned PDFs need OCR first. Tables are read as rows of text.
- The models are English only.
- Each question stands alone. There are no follow-up questions yet.
- The keyword index is held in memory, which suits thousands of documents rather than millions.
- One API key covers everything. There are no user accounts or per-document permissions.
- Verification catches missing sources, unrelated passages and wrong figures. It does not catch every
  misreading, which is why the source is always one click away.

## Development

```sh
pip install -e ".[dev]"
pytest && ruff check .          # fast: the tests use small stand-ins for the models
npm --prefix web test
npm --prefix web run dev        # expects the API on port 8000
```

## License

The code is [MIT](LICENSE). The sample documents are NIST publications, see
[`samples/README.md`](samples/README.md).
