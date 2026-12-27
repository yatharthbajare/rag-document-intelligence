"""Fast stand-ins for the two models, so the suite needs no downloads.

Both work on shared words. That is a poor search engine but a predictable one.
"""

import hashlib
import math

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

from sidenote.api import create_app
from sidenote.config import Settings
from sidenote.retrieval import tokenize
from sidenote.service import Sidenote

HANDBOOK = b"""# Staff handbook

## 1 Leave

### 1.1 Annual leave

Employees receive 25 days of annual leave each year. Unused days expire on 31 March.

### 1.2 Sick leave

Call your manager before 9 am when you are ill. A doctor's note is required after five days.

## 2 Equipment

Laptops are replaced every four years. Report a stolen laptop to security within one hour.
"""

TRAVEL = b"""<html><head><title>Travel policy</title></head><body>
<h2>Flights</h2><p>Book economy class for flights shorter than six hours.</p>
<h2>Hotels</h2><p>The nightly hotel limit is 180 euros.</p></body></html>"""


class WordEmbeddings(Embeddings):
    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * 256
        for word in tokenize(text):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1
        length = math.sqrt(sum(v * v for v in vector)) or 1
        return [v / length for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


def word_overlap(pairs):
    """Share of the first text's words that appear in the second."""
    scores = []
    for first, second in pairs:
        wanted, present = set(tokenize(first)), set(tokenize(second))
        scores.append(len(wanted & present) / max(1, len(wanted)))
    return scores


@pytest.fixture
def make_service(tmp_path):
    services = []

    def make(model=None, **overrides) -> Sidenote:
        settings = Settings(
            _env_file=None,
            **{"data_dir": tmp_path / "data", "web_dir": tmp_path / "none", **overrides},
        )
        service = Sidenote(settings, WordEmbeddings(), word_overlap, model)
        services.append(service)
        return service

    yield make
    for service in services:
        service.close()


@pytest.fixture
def service(make_service):
    service = make_service()
    service.add("handbook.md", HANDBOOK)
    service.add("travel.html", TRAVEL)
    return service


@pytest.fixture
def client(service):
    with TestClient(create_app(service=service)) as client:
        yield client
