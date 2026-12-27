from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Every setting can be overridden with a SIDENOTE_ environment variable or in .env."""

    model_config = SettingsConfigDict(env_prefix="SIDENOTE_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    samples_dir: Path = Path("samples")
    web_dir: Path = Path("web/dist")

    embedding_model: str = "Snowflake/snowflake-arctic-embed-s"
    reranker_model: str = "mixedbread-ai/mxbai-rerank-xsmall-v1"
    # "provider:model", as accepted by langchain's init_chat_model. Empty means extractive answers.
    llm: str = ""

    # Put in front of questions, not passages. Set it to whatever the embedding model expects.
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    chunk_chars: int = 1100
    dense_candidates: int = 20
    keyword_candidates: int = 10
    top_k: int = 6
    # Passages the reranker scores below this are never shown as sources.
    min_relevance: float = 0.04

    max_upload_mb: int = 20
    read_only: bool = False
    api_key: str = ""
