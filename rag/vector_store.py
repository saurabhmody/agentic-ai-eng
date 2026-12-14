"""Pinecone vector store. All config comes from environment variables.

Required: PINECONE_API_KEY, PINECONE_INDEX_NAME
Optional: PINECONE_CLOUD (default aws), PINECONE_REGION (default us-east-1),
          PINECONE_NAMESPACE (default empty = Pinecone's default namespace)
"""

import os
from typing import Any

from pinecone import Pinecone, ServerlessSpec

from rag.embeddings import EMBEDDING_DIMENSION, embed_query, embed_texts, get_embedding_model

_pc: Pinecone | None = None


class PineconeNotConfigured(RuntimeError):
    """Raised when required Pinecone env vars are missing."""


def _require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise PineconeNotConfigured(f"{name} is not set")
    return value


def get_pinecone() -> Pinecone:
    global _pc
    if _pc is None:
        _pc = Pinecone(api_key=_require_env("PINECONE_API_KEY"))
    return _pc


def get_index_name() -> str:
    return _require_env("PINECONE_INDEX_NAME")


def get_namespace() -> str:
    return os.getenv("PINECONE_NAMESPACE", "")


def get_index():
    return get_pinecone().Index(get_index_name())


def ensure_index() -> None:
    """Create the serverless index (cosine, 1536 dims) if it does not exist yet."""
    pc = get_pinecone()
    name = get_index_name()
    if pc.has_index(name):
        return
    pc.create_index(
        name=name,
        dimension=EMBEDDING_DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(
            cloud=os.getenv("PINECONE_CLOUD", "aws"),
            region=os.getenv("PINECONE_REGION", "us-east-1"),
        ),
    )


def upsert_chunks(chunks: list[dict[str, Any]], batch_size: int = 100) -> int:
    """Embed and upsert chunks. Each chunk: {"id": str, "text": str, "metadata": {...}?}.

    The text is stored in metadata["text"] so query() can return it.
    """
    index = get_index()
    total = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embed_texts([c["text"] for c in batch])
        index.upsert(
            vectors=[
                {
                    "id": c["id"],
                    "values": vec,
                    "metadata": {**c.get("metadata", {}), "text": c["text"]},
                }
                for c, vec in zip(batch, vectors)
            ],
            namespace=get_namespace(),
        )
        total += len(batch)
    return total


def query(question: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Embed the question with the same helper used at ingest, then search."""
    result = get_index().query(
        vector=embed_query(question),
        top_k=top_k,
        include_metadata=True,
        namespace=get_namespace(),
    )
    return [
        {"id": m.id, "score": m.score, "metadata": dict(m.metadata or {})}
        for m in result.matches
    ]


def pinecone_health() -> dict[str, Any]:
    """Check Pinecone is reachable. Never returns keys or raw error text."""
    status: dict[str, Any] = {
        "configured": bool(
            os.getenv("PINECONE_API_KEY", "").strip()
            and os.getenv("PINECONE_INDEX_NAME", "").strip()
        ),
        "embedding_model": get_embedding_model(),
        "expected_dimension": EMBEDDING_DIMENSION,
    }
    if not status["configured"]:
        status.update(ok=False, error="PINECONE_API_KEY and PINECONE_INDEX_NAME must be set")
        return status
    name = get_index_name()
    status["index"] = name
    try:
        pc = get_pinecone()
        if not pc.has_index(name):
            status.update(ok=False, error="index not found")
            return status
        info = pc.describe_index(name)
        stats = pc.Index(name).describe_index_stats()
        dim = getattr(info, "dimension", None)
        status.update(
            ok=dim == EMBEDDING_DIMENSION,
            index_dimension=dim,
            metric=getattr(info, "metric", None),
            total_vector_count=stats.total_vector_count,
        )
        if dim != EMBEDDING_DIMENSION:
            status["error"] = "index dimension does not match the embedding model"
    except Exception as exc:  # report only the type: messages can echo request details
        status.update(ok=False, error=f"Pinecone request failed ({type(exc).__name__})")
    return status
