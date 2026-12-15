"""Offline tests for rag.vector_store (no API keys, no network).

Run:  python -m pytest tests -q
Real Pinecone describe_index output is simulated with the SDK's own IndexModel type.
"""

import json

import msgspec
import pytest
from pinecone.models import IndexModel

from rag import vector_store as vs


def make_info(fields: dict) -> IndexModel:
    return msgspec.convert(
        {
            "name": "idx",
            "host": "idx-abc.svc.pinecone.io",
            "status": {"ready": True, "state": "Ready"},
            "deployment": {"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
            "deletion_protection": "disabled",
            "schema": {"fields": fields},
        },
        IndexModel,
    )


DENSE = {"type": "dense_vector", "dimension": 1536, "metric": "cosine"}


class FakeDocs:
    def __init__(self):
        self.upserts, self.searches = [], []

    def upsert(self, **kw):
        self.upserts.append(kw)

    def search(self, **kw):
        from pinecone.models.documents.document import Document

        self.searches.append(kw)

        class R:
            matches = [Document({"_id": "d#0", "_score": 0.9, "text": "hi", "document_id": "d",
                                 "chunk_index": 0, "source": "s", "embedding": [0.1]})]

        return R()


class FakeIndex:
    def __init__(self):
        self.documents = FakeDocs()
        self.vector_upserts = []

    def upsert(self, **kw):
        self.vector_upserts.append(kw)


class FakePC:
    def __init__(self, fields):
        self.info = make_info(fields)
        self.idx = FakeIndex()

    def describe_index(self, name):
        return self.info

    def index(self, host):
        return self.idx

    def Index(self, name):
        return self.idx


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("PINECONE_API_KEY", "k")
    monkeypatch.setenv("PINECONE_INDEX_NAME", "idx")
    monkeypatch.delenv("PINECONE_API_MODE", raising=False)
    monkeypatch.delenv("PINECONE_VECTOR_FIELD", raising=False)
    monkeypatch.delenv("PINECONE_NAMESPACE", raising=False)
    monkeypatch.setattr(vs, "embed_texts", lambda texts: [[0.1] * 1536 for _ in texts])
    monkeypatch.setattr(vs, "embed_query", lambda q: [0.1] * 1536)
    vs._detect.cache_clear()


def use(monkeypatch, fields):
    pc = FakePC(fields)
    monkeypatch.setattr(vs, "get_pinecone", lambda: pc)
    return pc


CHUNK = {"id": "d#0", "text": "hi", "metadata": {"document_id": "d", "chunk_index": 0, "source": "s"}}


def test_document_schema_index_uses_documents_api(monkeypatch):
    pc = use(monkeypatch, {"embedding": DENSE})
    assert vs.get_index_info()["mode"] == "documents"
    assert vs.upsert_chunks([CHUNK]) == 1
    call = pc.idx.documents.upserts[0]
    assert call["namespace"] == "__default__"
    doc = call["documents"][0]
    assert doc["_id"] == "d#0" and len(doc["embedding"]) == 1536
    assert (doc["document_id"], doc["chunk_index"], doc["source"], doc["text"]) == ("d", 0, "s", "hi")
    assert pc.idx.vector_upserts == []


def test_documents_query_returns_same_shape(monkeypatch):
    pc = use(monkeypatch, {"embedding": DENSE})
    out = vs.query("q", top_k=3)
    assert out == [{"id": "d#0", "score": 0.9,
                    "metadata": {"text": "hi", "document_id": "d", "chunk_index": 0, "source": "s"}}]
    s = pc.idx.documents.searches[0]
    assert s["top_k"] == 3
    assert s["score_by"][0]["type"] == "dense_vector" and s["score_by"][0]["fields"] == ["embedding"]


def test_classic_index_uses_vectors_api(monkeypatch):
    pc = use(monkeypatch, {"_values": DENSE})
    assert vs.get_index_info()["mode"] == "vectors"
    vs.upsert_chunks([CHUNK])
    assert pc.idx.vector_upserts and not pc.idx.documents.upserts


def test_forced_mode_and_namespace(monkeypatch):
    pc = use(monkeypatch, {"embedding": DENSE})
    monkeypatch.setenv("PINECONE_API_MODE", "vectors")
    monkeypatch.setenv("PINECONE_NAMESPACE", "ns")
    assert vs.get_index_info()["mode"] == "vectors"
    monkeypatch.setenv("PINECONE_API_MODE", "documents")
    vs.upsert_chunks([CHUNK])
    assert pc.idx.documents.upserts[0]["namespace"] == "ns"


def test_two_dense_fields_needs_choice(monkeypatch):
    use(monkeypatch, {"a": DENSE, "b": DENSE})
    with pytest.raises(RuntimeError, match="PINECONE_VECTOR_FIELD"):
        vs.get_index_info()
    monkeypatch.setenv("PINECONE_VECTOR_FIELD", "b")
    vs._detect.cache_clear()
    assert vs.get_index_info()["vector_field"] == "b"


# ---- batching (fix for 413 PAYLOAD_TOO_LARGE) ----

def many(n):
    return [{"id": f"d#{i}", "text": f"t{i}", "metadata": {"document_id": "d", "chunk_index": i, "source": "s"}}
            for i in range(n)]


def test_documents_upsert_is_batched(monkeypatch):
    monkeypatch.setenv("UPSERT_BATCH_SIZE", "10")
    pc = use(monkeypatch, {"embedding": DENSE})
    assert vs.upsert_chunks(many(25)) == 25
    sizes = [len(c["documents"]) for c in pc.idx.documents.upserts]
    assert sizes == [10, 10, 5]
    ids = [d["_id"] for c in pc.idx.documents.upserts for d in c["documents"]]
    assert ids == [f"d#{i}" for i in range(25)]


def test_vectors_upsert_is_batched(monkeypatch):
    monkeypatch.setenv("UPSERT_BATCH_SIZE", "4")
    pc = use(monkeypatch, {"_values": DENSE})
    assert vs.upsert_chunks(many(9)) == 9
    assert [len(c["vectors"]) for c in pc.idx.vector_upserts] == [4, 4, 1]


def test_default_batch_size_is_conservative(monkeypatch):
    monkeypatch.delenv("UPSERT_BATCH_SIZE", raising=False)
    pc = use(monkeypatch, {"embedding": DENSE})
    vs.upsert_chunks(many(60))
    assert max(len(c["documents"]) for c in pc.idx.documents.upserts) <= 25


def test_large_payload_split_by_size(monkeypatch):
    monkeypatch.setenv("UPSERT_BATCH_SIZE", "1000")
    monkeypatch.setattr(vs, "embed_texts", lambda texts: [[0.123456789012345] * 1536 for _ in texts])
    pc = use(monkeypatch, {"embedding": DENSE})
    vs.upsert_chunks(many(100))
    calls = pc.idx.documents.upserts
    assert len(calls) > 1
    assert all(len(json.dumps(c["documents"])) <= vs.MAX_REQUEST_BYTES + 40_000 for c in calls)


def test_embeddings_called_per_batch(monkeypatch):
    monkeypatch.setenv("UPSERT_BATCH_SIZE", "10")
    seen = []
    monkeypatch.setattr(vs, "embed_texts", lambda texts: seen.append(len(texts)) or [[0.1] * 1536 for _ in texts])
    use(monkeypatch, {"embedding": DENSE})
    vs.upsert_chunks(many(25))
    assert seen == [10, 10, 5]


def test_failed_batch_reports_chunks_already_written(monkeypatch):
    monkeypatch.setenv("UPSERT_BATCH_SIZE", "10")
    pc = use(monkeypatch, {"embedding": DENSE})
    real = pc.idx.documents.upsert

    def flaky(**kw):
        if len(pc.idx.documents.upserts) == 2:
            raise RuntimeError("boom")
        real(**kw)

    monkeypatch.setattr(pc.idx.documents, "upsert", flaky)
    with pytest.raises(vs.UpsertError) as ei:
        vs.upsert_chunks(many(25))
    assert ei.value.written == 20 and "20 of 25 chunks were already written" in str(ei.value)
