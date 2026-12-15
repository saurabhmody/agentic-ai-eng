"""Single embedding helper used at BOTH ingest and query time.

Keeping one function (and one model setting) means chunks and questions are always
embedded with the same model, so their vectors live in the same space.
"""

import os
from contextlib import contextmanager
from contextvars import ContextVar

from openai import OpenAI

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
# text-embedding-3-small returns 1536-dimensional vectors; the Pinecone index must match.
EMBEDDING_DIMENSION = 1536

_client: OpenAI | None = None


# Optional per-request counter: while track_embedding_usage() is active, every embed_texts()
# call in the same request adds its token count here (used by /ask to report embedding cost).
_usage_counter: ContextVar[dict | None] = ContextVar("embedding_usage", default=None)


@contextmanager
def track_embedding_usage():
    """Yield a dict whose "tokens" key accumulates embedding tokens used inside the block."""
    counter = {"tokens": 0}
    token = _usage_counter.set(counter)
    try:
        yield counter
    finally:
        _usage_counter.reset(token)


def get_embedding_model() -> str:
    return os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def _get_client() -> OpenAI:
    # Same lazy pattern as main.get_client(); reads OPENAI_API_KEY from the environment.
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def embed_texts(texts: list[str], client: OpenAI | None = None) -> list[list[float]]:
    """Embed a batch of texts. Use this for ingest and for queries."""
    if not texts:
        return []
    response = (client or _get_client()).embeddings.create(
        model=get_embedding_model(), input=texts
    )
    counter = _usage_counter.get()
    usage = getattr(response, "usage", None)
    if counter is not None and usage is not None:
        counter["tokens"] += getattr(usage, "total_tokens", 0) or 0
    return [item.embedding for item in response.data]


def embed_query(text: str, client: OpenAI | None = None) -> list[float]:
    return embed_texts([text], client)[0]
