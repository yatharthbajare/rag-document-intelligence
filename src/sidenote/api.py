from __future__ import annotations

import json
import logging
import secrets
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import PurePath
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import Settings
from .models import Answer, AskRequest, Document, Passage, Retrieved, SearchRequest
from .parsing import ParseError
from .service import DuplicateDocument, Sidenote, UnknownDocument, create_service

log = logging.getLogger(__name__)


def get_service(request: Request) -> Sidenote:
    return request.app.state.service


Service = Annotated[Sidenote, Depends(get_service)]


def require_key(service: Service, x_api_key: Annotated[str, Header()] = "") -> None:
    expected = service.settings.api_key
    if expected and not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(401, "Send a valid key in the X-API-Key header.")


def require_writable(service: Service) -> None:
    if service.settings.read_only:
        raise HTTPException(403, "This is a read-only demo. Run Sidenote yourself to use this.")


public = APIRouter(prefix="/api")
api = APIRouter(prefix="/api", dependencies=[Depends(require_key)])
Writable = Depends(require_writable)


@public.get("/health")
def health(service: Service) -> dict:
    return {
        "status": "ok",
        "version": __version__,
        "mode": "generative" if service.llm else "extractive",
        "read_only": service.settings.read_only,
        "needs_key": bool(service.settings.api_key),
        "max_upload_mb": service.settings.max_upload_mb,
    }


@api.get("/documents")
def list_documents(service: Service) -> list[Document]:
    return service.store.documents()


@api.post("/documents", status_code=201, dependencies=[Writable])
def upload_document(service: Service, file: Annotated[UploadFile, File()]) -> Document:
    limit = service.settings.max_upload_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"Files can be up to {service.settings.max_upload_mb} MB.")
    try:
        return service.add(PurePath(file.filename or "untitled").name, data)
    except DuplicateDocument as error:
        raise HTTPException(409, str(error)) from error
    except ParseError as error:
        raise HTTPException(422, str(error)) from error


@api.post("/documents/samples", status_code=201, dependencies=[Writable])
def load_samples(service: Service) -> list[Document]:
    """Add the bundled sample library. Files that are already there are skipped."""
    return service.add_samples()


@api.delete("/documents/{document_id}", status_code=204, dependencies=[Writable])
def delete_document(service: Service, document_id: str) -> None:
    try:
        service.delete(document_id)
    except UnknownDocument as error:
        raise HTTPException(404, "No such document.") from error


@api.get("/documents/{document_id}/passages")
def read_document(service: Service, document_id: str) -> list[Passage]:
    try:
        return service.passages(document_id)
    except UnknownDocument as error:
        raise HTTPException(404, "No such document.") from error


@api.post("/search")
def search(service: Service, body: SearchRequest) -> list[Retrieved]:
    """Retrieval only: ranked passages with the rank each stage gave them."""
    return service.search(body.question, body.document_ids, body.file_types, body.top_k)


@api.post("/ask")
def ask(service: Service, body: AskRequest) -> Answer:
    return service.ask(body.question, document_ids=body.document_ids, file_types=body.file_types)


@api.post("/ask/stream")
def ask_stream(service: Service, body: AskRequest) -> StreamingResponse:
    """The same answer as /ask, as server-sent events: sources, text, then answer or error."""

    def events() -> Iterator[str]:
        try:
            for name, value in service.ask_stream(
                body.question, document_ids=body.document_ids, file_types=body.file_types
            ):
                if isinstance(value, Answer):
                    payload = value.model_dump_json()
                elif isinstance(value, str):
                    payload = json.dumps(value)
                else:
                    payload = json.dumps([source.model_dump() for source in value])
                yield f"event: {name}\ndata: {payload}\n\n"
        except Exception:  # The response has started, so this can only be reported in the stream.
            log.exception("Answering failed")
            message = "The answer couldn't be finished. Try again, or check the server log."
            yield f"event: error\ndata: {json.dumps(message)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# The log holds everyone's questions, so a public read-only demo doesn't serve it.
@api.get("/audit", dependencies=[Writable])
def audit_log(
    service: Service,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[Answer]:
    """Every answer given, newest first, with the passages and scores it was based on."""
    return service.store.answers(limit, offset)


@api.get("/audit/{answer_id}", dependencies=[Writable])
def audit_entry(service: Service, answer_id: str) -> Answer:
    if answer := service.store.answer(answer_id):
        return answer
    raise HTTPException(404, "No such answer.")


def create_app(settings: Settings | None = None, service: Sidenote | None = None) -> FastAPI:
    settings = settings or (service.settings if service else Settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service or create_service(settings)
        yield
        app.state.service.close()

    app = FastAPI(
        title="Sidenote",
        version=__version__,
        description="Ask questions of your documents and get the passage behind every statement.",
        lifespan=lifespan,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
    )
    app.include_router(public)
    app.include_router(api)
    if settings.web_dir.is_dir():
        app.mount("/", StaticFiles(directory=settings.web_dir, html=True), name="web")
    return app
