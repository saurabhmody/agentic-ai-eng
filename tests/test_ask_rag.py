"""Offline tests for RAG-grounded POST /ask (no API keys, no network)."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

import main

client = TestClient(main.app)

MATCHES = [
    {"id": "doc-1#0", "score": 0.83, "metadata": {"document_id": "doc-1", "chunk_index": 0, "source": "rag.txt", "text": "RAG retrieves chunks first."}},
    {"id": "doc-1#1", "score": 0.7, "metadata": {"document_id": "doc-1", "chunk_index": 1, "source": "rag.txt", "text": "Then it generates."}},
]


def fake_vector_query(matches, tokens=10):
    def _q(question, top_k=5, usage=None):
        _q.calls.append((question, top_k))
        if usage is not None:
            usage["tokens"] = tokens
        return matches

    _q.calls = []
    return _q


def fake_model(monkeypatch):
    seen = {}

    def fake(question, model):
        seen["prompt"] = question
        return main.Answer(answer="RAG retrieves first [doc-1]", confidence=0.9, sources_needed=False), 100, 80, 20

    monkeypatch.setattr(main, "call_structured_model", fake)
    return seen


def test_grounded_answer(monkeypatch):
    q = fake_vector_query(MATCHES)
    monkeypatch.setattr(main, "vector_query", q)
    seen = fake_model(monkeypatch)
    r = client.post("/ask", json={"question": "What is RAG?"})
    assert r.status_code == 200
    body = r.json()
    assert body["grounded"] is True
    assert q.calls == [("What is RAG?", 5)]
    assert "RAG retrieves chunks first." in seen["prompt"] and "[document_id: doc-1 | chunk 1]" in seen["prompt"]
    assert "ONLY the context" in seen["prompt"] and "Question: What is RAG?" in seen["prompt"]
    assert [c["id"] for c in body["retrieval"]["chunks"]] == ["doc-1#0", "doc-1#1"]
    assert body["retrieval"]["chunks"][0]["document_id"] == "doc-1"
    assert body["tokens_used"] == 110  # 100 chat + 10 embedding
    assert body["cost_usd"] > main.compute_cost_usd("gpt-4o-mini", 80, 20)  # embedding cost added


def test_top_k_from_env(monkeypatch):
    q = fake_vector_query(MATCHES)
    monkeypatch.setattr(main, "vector_query", q)
    monkeypatch.setenv("RAG_TOP_K", "3")
    fake_model(monkeypatch)
    client.post("/ask", json={"question": "x"})
    assert q.calls[-1][1] == 3


def test_no_matches_refuses_without_llm(monkeypatch):
    monkeypatch.setattr(main, "vector_query", fake_vector_query([]))
    monkeypatch.setattr(main, "get_client", lambda: (_ for _ in ()).throw(AssertionError("LLM called")))
    body = client.post("/ask", json={"question": "x"}).json()
    assert body["answer"]["answer"] == main.NO_CONTEXT_ANSWER
    assert body["answer"]["confidence"] == 0.0 and body["grounded"] is False
    assert body["retrieval"]["status"] == "no_matches"


def test_not_configured_falls_back_to_plain_ask(monkeypatch):
    def nc(question, top_k=5, usage=None):
        raise main.PineconeNotConfigured("PINECONE_API_KEY is not set")

    monkeypatch.setattr(main, "vector_query", nc)
    seen = fake_model(monkeypatch)
    body = client.post("/ask", json={"question": "hi"}).json()
    assert seen["prompt"] == "hi"  # no grounding prompt
    assert body["grounded"] is False and body["retrieval"]["status"] == "not_configured"
    assert body["tokens_used"] == 100


def test_retrieval_failure_is_502(monkeypatch):
    def boom(question, top_k=5, usage=None):
        raise RuntimeError("bad key sk-abcdefghijklmnop")

    monkeypatch.setattr(main, "vector_query", boom)
    r = client.post("/ask", json={"question": "x"})
    assert r.status_code == 502 and "sk-abcdef" not in r.json()["detail"]


def test_use_retrieval_false_skips_vector_store(monkeypatch):
    monkeypatch.setattr(main, "vector_query", lambda *a, **k: (_ for _ in ()).throw(AssertionError("retrieved")))
    seen = fake_model(monkeypatch)
    body = client.post("/ask", json={"question": "hi", "use_retrieval": False}).json()
    assert seen["prompt"] == "hi" and body["retrieval"]["status"] == "disabled" and body["grounded"] is False


def test_embedding_usage_collected(monkeypatch):
    from rag import embeddings

    fake_client = SimpleNamespace(
        embeddings=SimpleNamespace(
            create=lambda model, input: SimpleNamespace(
                data=[SimpleNamespace(embedding=[0.1])], usage=SimpleNamespace(total_tokens=7)
            )
        )
    )
    usage = {}
    embeddings.embed_query("q", client=fake_client, usage=usage)
    assert usage == {"tokens": 7}
