"""Offline tests for GET /debug/retrieve (no API keys, no network)."""

from fastapi.testclient import TestClient

import main

client = TestClient(main.app)


def fake_query(question, top_k=5):
    fake_query.calls.append((question, top_k))
    return [
        {"id": "doc-1#0", "score": 0.83, "metadata": {"document_id": "doc-1", "chunk_index": 0, "source": "rag.txt", "text": "RAG is..."}},
        {"id": "doc-1#1", "score": 0.7, "metadata": {"document_id": "doc-1", "chunk_index": 1, "source": "rag.txt", "text": "More"}},
    ]


fake_query.calls = []


def test_returns_ranked_chunks_and_never_calls_llm(monkeypatch):
    monkeypatch.setattr(main, "vector_query", fake_query)
    monkeypatch.setattr(main, "get_client", lambda: (_ for _ in ()).throw(AssertionError("LLM called")))
    r = client.get("/debug/retrieve", params={"q": "What is RAG?"})
    assert r.status_code == 200
    body = r.json()
    assert body["top_k"] == 5 and fake_query.calls[-1] == ("What is RAG?", 5)
    assert [x["rank"] for x in body["results"]] == [1, 2]
    assert body["results"][0] | {} == {"rank": 1, "score": 0.83, "id": "doc-1#0", "document_id": "doc-1", "chunk_index": 0, "source": "rag.txt", "text": "RAG is..."}


def test_top_k_param(monkeypatch):
    monkeypatch.setattr(main, "vector_query", fake_query)
    client.get("/debug/retrieve", params={"q": "x", "top_k": 2})
    assert fake_query.calls[-1] == ("x", 2)
    assert client.get("/debug/retrieve", params={"q": "x", "top_k": 0}).status_code == 422


def test_empty_q_is_400():
    assert client.get("/debug/retrieve").status_code == 400
    assert client.get("/debug/retrieve", params={"q": "   "}).status_code == 400


def test_backend_failure_is_502_and_scrubbed(monkeypatch):
    def boom(q, top_k=5):
        raise RuntimeError("bad key sk-abcdefghijklmnop")

    monkeypatch.setattr(main, "vector_query", boom)
    r = client.get("/debug/retrieve", params={"q": "x"})
    assert r.status_code == 502
    assert "RuntimeError" in r.json()["detail"] and "sk-abcdef" not in r.json()["detail"]


def test_not_configured_is_503(monkeypatch):
    def nc(q, top_k=5):
        raise main.PineconeNotConfigured("PINECONE_API_KEY is not set")

    monkeypatch.setattr(main, "vector_query", nc)
    assert client.get("/debug/retrieve", params={"q": "x"}).status_code == 503
