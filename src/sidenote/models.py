from typing import Literal

from pydantic import BaseModel, Field, field_validator

FileType = Literal["pdf", "markdown", "html"]


class Block(BaseModel):
    """A paragraph, list, table or code block, with where it was found."""

    text: str
    section: list[str] = []
    page: int | None = None


class Passage(BaseModel):
    """The unit that is indexed, retrieved and cited."""

    id: str
    document_id: str
    title: str
    ordinal: int
    text: str
    section: list[str] = []
    page_start: int | None = None
    page_end: int | None = None

    @property
    def context(self) -> str:
        """Passage text under its title and headings, which is what gets embedded and searched."""
        return " > ".join([self.title, *self.section]) + "\n" + self.text


class Document(BaseModel):
    id: str
    title: str
    filename: str
    file_type: FileType
    pages: int | None
    passages: int
    size_bytes: int
    added_at: str


class Retrieved(BaseModel):
    """A passage and the evidence for why it was chosen."""

    passage: Passage
    relevance: float
    dense_rank: int | None = None
    keyword_rank: int | None = None
    rerank_rank: int


class Citation(BaseModel):
    source: int = Field(description="1-based position in the answer's sources list")
    quote: str = Field(description="The sentence in the source that best supports the statement")
    support: float = Field(ge=0, le=1)


class Statement(BaseModel):
    text: str
    citations: list[Citation] = []
    status: Literal["supported", "weak", "uncited"]


class Answer(BaseModel):
    id: str
    asked_at: str
    question: str
    answered: bool
    mode: Literal["extractive", "generative"]
    model: str
    statements: list[Statement]
    sources: list[Retrieved]
    retrieval_ms: int
    total_ms: int


class AskRequest(BaseModel):
    question: str = Field(max_length=1000)
    document_ids: list[str] | None = Field(
        default=None, description="Limit the search to these documents. Omit to search all."
    )
    file_types: list[FileType] | None = None

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if len(value.strip()) < 3:
            raise ValueError("Ask a question of at least 3 characters.")
        return value.strip()


class SearchRequest(AskRequest):
    top_k: int = Field(default=6, ge=1, le=20)
