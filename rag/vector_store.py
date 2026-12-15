"""Pinecone vector store. All config comes from environment variables.

Required: PINECONE_API_KEY, PINECONE_INDEX_NAME
Optional: PINECONE_CLOUD (default aws), PINECONE_REGION (default us-east-1),
          PINECONE_NAMESPACE (default empty = Pinecone's default namespace),
          PINECONE_API_MODE (auto | vectors | documents, default auto),
          PINECONE_VECTOR_FIELD (documents mode: name of the dense vector field;
          default = the index's only dense_vector field)

Two kinds of Pinecone index exist, and they accept writes through different APIs:

* Classic index (has a reserved "_values" vector field): vectors API, index.upsert()/query().
* Document-schema index (any other schema, e.g. created in the newer Pinecone console):
  documents API, index.documents.upsert()/search(). The vectors API is refused with
  "This index has a document schema, so writes must go through the documents API".

PINECONE_API_MODE=auto (default) looks at the index schema and picks for you.
Documents mode needs the pinecone Python SDK 10 or newer.
"""

import os
from functools import lru_cache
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


# Pinecone's documents API requires a non-empty namespace; this is the name of the
# namespace the vectors API calls "" (the default one).
DEFAULT_DOCUMENTS_NAMESPACE = "__default__"

# Fields that are not user metadata when reading a document back.
_RESERVED_FIELDS = {"_id", "_score"}


def get_index():
    """Classic (vectors API) index handle."""
    return get_pinecone().Index(get_index_name())


def _field_type(field: Any) -> str | None:
    """Type of a schema field, whether the SDK gives a dict or a typed object."""
    if isinstance(field, dict):
        return field.get("type")
    t = getattr(field, "type", None)
    if t is not None:
        return t
    # The SDK tags its field classes by name, e.g. DenseVectorField.
    return {"DenseVectorField": "dense_vector", "SparseVectorField": "sparse_vector"}.get(
        type(field).__name__
    )


def _field_attr(field: Any, name: str) -> Any:
    return field.get(name) if isinstance(field, dict) else getattr(field, name, None)


@lru_cache(maxsize=8)
def _detect(index_name: str, mode_setting: str, vector_field_setting: str) -> dict[str, Any]:
    """Work out which API to use. Returns {"mode", "host", "vector_field", "dimension", "metric"}.

    Cached per (index, settings) so we call describe_index once, not on every request.
    """
    info = get_pinecone().describe_index(index_name)
    fields = dict(getattr(getattr(info, "schema", None), "fields", None) or {})
    dense = {n: f for n, f in fields.items() if _field_type(f) == "dense_vector"}

    mode = mode_setting
    if mode == "auto":
        # "_values" is the reserved name of a classic index's vector field.
        mode = "vectors" if (not fields or "_values" in fields) else "documents"

    result: dict[str, Any] = {"mode": mode, "host": getattr(info, "host", None)}
    if mode == "vectors":
        field = dense.get("_values")
        result.update(
            vector_field="_values",
            dimension=_field_attr(field, "dimension") if field else getattr(info, "dimension", None),
            metric=_field_attr(field, "metric") if field else getattr(info, "metric", None),
        )
        return result

    name = vector_field_setting or ("_values" if "_values" in dense else None)
    if not name:
        if len(dense) == 1:
            name = next(iter(dense))
        elif not dense:
            raise RuntimeError(
                "This index has no dense_vector field, so it cannot store OpenAI embeddings. "
                "Create an index with a dense_vector field of dimension "
                f"{EMBEDDING_DIMENSION}."
            )
        else:
            raise RuntimeError(
                f"This index has several dense vector fields ({', '.join(dense)}). "
                "Set PINECONE_VECTOR_FIELD to the one to use."
            )
    if name not in dense:
        raise RuntimeError(
            f"PINECONE_VECTOR_FIELD={name!r} is not a dense_vector field of this index "
            f"(dense fields: {', '.join(dense) or 'none'})."
        )
    result.update(
        vector_field=name,
        dimension=_field_attr(dense[name], "dimension"),
        metric=_field_attr(dense[name], "metric"),
    )
    return result


def get_api_mode_setting() -> str:
    mode = os.getenv("PINECONE_API_MODE", "auto").strip().lower() or "auto"
    if mode not in ("auto", "vectors", "documents"):
        raise PineconeNotConfigured("PINECONE_API_MODE must be auto, vectors or documents")
    return mode


def get_index_info() -> dict[str, Any]:
    return _detect(
        get_index_name(),
        get_api_mode_setting(),
        os.getenv("PINECONE_VECTOR_FIELD", "").strip(),
    )


def _documents_index(info: dict[str, Any]):
    """Index handle for the documents API (needs pinecone SDK >= 10)."""
    index = get_pinecone().index(host=info["host"])
    if not hasattr(index, "documents"):
        raise RuntimeError(
            "This index needs the Pinecone documents API, which requires the pinecone "
            "Python package version 10 or newer. Run: pip install -U -r requirements.txt"
        )
    return index


def _documents_namespace() -> str:
    return get_namespace() or DEFAULT_DOCUMENTS_NAMESPACE


def ensure_index() -> None:
    """Create the serverless index (cosine, 1536 dims) if it does not exist yet."""
    pc = get_pinecone()
    name = get_index_name()
    if pc.has_index(name):
        return
    if get_api_mode_setting() == "documents":
        pc.indexes.create(
            name=name,
            schema={
                "fields": {
                    os.getenv("PINECONE_VECTOR_FIELD", "").strip() or "embedding": {
                        "type": "dense_vector",
                        "dimension": EMBEDDING_DIMENSION,
                        "metric": "cosine",
                    }
                }
            },
            deployment={
                "deployment_type": "managed",
                "cloud": os.getenv("PINECONE_CLOUD", "aws"),
                "region": os.getenv("PINECONE_REGION", "us-east-1"),
            },
        )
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
    info = get_index_info()
    if info["mode"] == "documents":
        return _upsert_documents(chunks, info, min(batch_size, 96))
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


def _upsert_documents(chunks: list[dict[str, Any]], info: dict[str, Any], batch_size: int) -> int:
    """Documents API upsert: one document per chunk, metadata as top-level fields."""
    index = _documents_index(info)
    field = info["vector_field"]
    total = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embed_texts([c["text"] for c in batch])
        documents = []
        for c, vec in zip(batch, vectors):
            meta = {k: v for k, v in c.get("metadata", {}).items() if v is not None}
            # Same keys as the vectors path (document_id, chunk_index, source, text).
            documents.append({**meta, "text": c["text"], "_id": c["id"], field: vec})
        index.documents.upsert(namespace=_documents_namespace(), documents=documents)
        total += len(batch)
    return total


def _query_documents(
    question: str, top_k: int, info: dict[str, Any], usage: dict | None = None
) -> list[dict[str, Any]]:
    field = info["vector_field"]
    result = _documents_index(info).documents.search(
        namespace=_documents_namespace(),
        top_k=top_k,
        score_by=[{"type": "dense_vector", "fields": [field], "values": embed_query(question, usage=usage)}],
        include_fields=["*"],
    )
    matches = []
    for m in result.matches:
        data = m.to_dict() if hasattr(m, "to_dict") else dict(m)
        metadata = {k: v for k, v in data.items() if k not in _RESERVED_FIELDS and k != field}
        matches.append({"id": m.id, "score": m.score, "metadata": metadata})
    return matches


def query(question: str, top_k: int = 5, usage: dict | None = None) -> list[dict[str, Any]]:
    """Embed the question with the same helper used at ingest, then search.

    Returns [{"id", "score", "metadata": {...}}, ...] for both index kinds.
    Pass a dict as `usage` to learn how many embedding tokens the question cost.
    """
    info = get_index_info()
    if info["mode"] == "documents":
        return _query_documents(question, top_k, info, usage)
    result = get_index().query(
        vector=embed_query(question, usage=usage),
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
        detected = get_index_info()
        dim = detected["dimension"]
        status.update(
            ok=dim == EMBEDDING_DIMENSION,
            api_mode=detected["mode"],
            index_dimension=dim,
            metric=detected["metric"],
        )
        if detected["mode"] == "vectors":
            status["total_vector_count"] = pc.Index(name).describe_index_stats().total_vector_count
        else:
            status["vector_field"] = detected["vector_field"]
        if dim != EMBEDDING_DIMENSION:
            status["error"] = "index dimension does not match the embedding model"
    except PineconeNotConfigured as exc:  # a bad PINECONE_API_MODE value is safe to show
        status.update(ok=False, error=str(exc))
    except RuntimeError as exc:  # our own schema/SDK messages contain no secrets
        status.update(ok=False, error=str(exc))
    except Exception as exc:  # report only the type: messages can echo request details
        status.update(ok=False, error=f"Pinecone request failed ({type(exc).__name__})")
    return status
