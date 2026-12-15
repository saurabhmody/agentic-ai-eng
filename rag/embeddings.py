"""Single embedding helper used at BOTH ingest and query time.

Keeping one function (and one model setting) means chunks and questions are always
embedded with the same model, so their vectors live in the same space.
"""

import os

from openai import OpenAI

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
# text-embedding-3-small returns 1536-dimensional vectors; the Pinecone index must match.
EMBEDDING_DIMENSION = 1536

_client: OpenAI | None = None


def get_embedding_model() -> str:
    return os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def _get_client() -> OpenAI:
    # Same lazy pattern as main.get_client(); reads OPENAI_API_KEY from the environment.
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def embed_texts(
    texts: list[str], client: OpenAI | None = None, usage: dict | None = None
) -> list[list[float]]:
    """Embed a batch of texts. Use this for ingest and for queries.

    If you pass a dict as `usage`, the tokens OpenAI billed are added to usage["tokens"].
    """
    if not texts:
        return []
    response = (client or _get_client()).embeddings.create(
        model=get_embedding_model(), input=texts
    )
    if usage is not None and getattr(response, "usage", None) is not None:
        usage["tokens"] = usage.get("tokens", 0) + response.usage.total_tokens
    return [item.embedding for item in response.data]


def embed_query(text: str, client: OpenAI | None = None, usage: dict | None = None) -> list[float]:
    return embed_texts([text], client, usage)[0]
