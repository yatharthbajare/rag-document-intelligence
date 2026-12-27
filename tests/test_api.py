import json

import pytest
from fastapi.testclient import TestClient

from sidenote.api import create_app


def upload(client, name="a.md", data=b"# A\n\nThe fee is 40 euros."):
    return client.post("/api/documents", files={"file": (name, data)})


def test_upload_list_read_delete(client):
    created = upload(client)
    assert created.status_code == 201
    document = created.json()
    assert document["title"] == "A" and document["passages"] == 1
    assert document["id"] in [d["id"] for d in client.get("/api/documents").json()]
    passages = client.get(f"/api/documents/{document['id']}/passages").json()
    assert passages[0]["text"] == "The fee is 40 euros."
    assert client.delete(f"/api/documents/{document['id']}").status_code == 204
    assert client.get(f"/api/documents/{document['id']}/passages").status_code == 404
    assert client.delete(f"/api/documents/{document['id']}").status_code == 404


def test_upload_errors(client, make_service):
    assert upload(client).status_code == 201
    assert upload(client).status_code == 409
    assert upload(client, "a.docx").status_code == 422


def test_upload_size_limit(make_service):
    with TestClient(create_app(service=make_service(max_upload_mb=1))) as client:
        assert upload(client, data=b"x" * (1024 * 1024 + 1)).status_code == 413


def test_ask_returns_citations_and_logs_them(client):
    answer = client.post("/api/ask", json={"question": "How many days of annual leave?"}).json()
    assert answer["answered"]
    citation = answer["statements"][0]["citations"][0]
    source = answer["sources"][citation["source"] - 1]["passage"]
    assert citation["quote"] in source["text"]
    assert client.get(f"/api/audit/{answer['id']}").json() == answer
    assert client.get("/api/audit").json()[0]["id"] == answer["id"]


@pytest.mark.parametrize("question", ["", "  a ", "x" * 1001])
def test_bad_questions_are_rejected(client, question):
    assert client.post("/api/ask", json={"question": question}).status_code == 422


def events(response) -> list[tuple[str, object]]:
    return [
        (block.split("\n")[0].removeprefix("event: "), json.loads(block.split("\ndata: ")[1]))
        for block in response.text.strip().split("\n\n")
    ]


def test_stream_ends_with_the_same_answer(client):
    received = events(client.post("/api/ask/stream", json={"question": "nightly hotel limit"}))
    assert [name for name, _ in received] == ["sources", "answer"]
    assert "180 euros" in received[-1][1]["statements"][0]["text"]


def test_stream_reports_failures_without_leaking_them(client, service, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(service.retriever, "search", fail)
    [(name, message)] = events(client.post("/api/ask/stream", json={"question": "hotel limit"}))
    assert name == "error" and "secret" not in message


def test_api_key(make_service):
    with TestClient(create_app(service=make_service(api_key="k"))) as client:
        assert client.get("/api/health").json()["needs_key"] is True
        assert client.get("/api/documents").status_code == 401
        assert client.get("/api/documents", headers={"X-API-Key": "no"}).status_code == 401
        assert client.get("/api/documents", headers={"X-API-Key": "k"}).status_code == 200


def test_read_only_demo_blocks_changes_and_hides_the_log(make_service):
    with TestClient(create_app(service=make_service(read_only=True))) as client:
        assert upload(client).status_code == 403
        assert client.get("/api/audit").status_code == 403
        assert client.post("/api/ask", json={"question": "anything here"}).status_code == 200
