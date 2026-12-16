"""Offline tests for RAG-grounded POST /ask (no API keys, no network)."""

import pytest
from fastapi.testclient import TestClient

import main
from rag import embeddings
from rag.vector_store import PineconeNotConfigured

client = TestClient(main.app)

MATCHES = [
    {"id": "doc-1#0", "score": 0.83, "metadata": {"document_id": "doc-1", "chunk_index": 0, "source": "rag.txt", "text": "RAG means retrieval augmented generation."}},
    {"id": "doc-2#3", "score": 0.61, "metadata": {"document_id": "doc-2", "chunk_index": 3, "source": "x.txt", "text": "Chunks are embedded."}},
]


class FakeCompletion:
    def __init__(self):
        class U:
            total_tokens, prompt_tokens, completion_tokens = 150, 100, 50

        self.usage = U()

        class M:
            parsed = main.Answer(answer="RAG is retrieval augmented generation [doc-1].", confidence=0.9, sources_needed=False)

        class C:
            message = M()

        self.choices = [C()]


class FakeLLM:
    def __init__(self):
        self.calls = []
        outer = self

        class Completions:
            def parse(self, **kw):
                outer.calls.append(kw)
                return FakeCompletion()

        class Chat:
            completions = Completions()

        self.chat = Chat()


@pytest.fixture
def llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(main, "get_client", lambda: fake)
    return fake


def fake_query_factory(matches, tokens=7):
    def fake_query(question, top_k=5):
        # Mimic embed_texts() reporting usage into the active tracker.
        counter = embeddings._usage_counter.get()
        if counter is not None:
            counter["tokens"] += tokens
        fake_query.top_k = top_k
        return matches

    return fake_query


def test_grounded_answer_prompt_chunks_and_cost(monkeypatch, llm):
    monkeypatch.setattr(main, "vector_query", fake_query_factory(MATCHES))
    monkeypatch.delenv("RAG_TOP_K", raising=False)
    r = client.post("/ask", json={"question": "What is RAG?"})
    assert r.status_code == 200
    body = r.json()
    assert body["retrieval"]["status"] == "grounded"
    assert [(c["document_id"], c["chunk_index"], c["score"]) for c in body["retrieval"]["chunks"]] == [("doc-1", 0, 0.83), ("doc-2", 3, 0.61)]
    assert body["retrieval"]["top_k"] == 5
    assert body["tokens_used"] == 150 + 7  # chat + embedding
    chat_cost = main.compute_cost_usd("gpt-4o-mini", 100, 50)
    assert body["cost_usd"] == pytest.approx(chat_cost + 7 / 1000 * 0.00002, abs=1e-6)
    msgs = llm.calls[0]["messages"]
    assert msgs[0]["role"] == "system" and "ONLY" in msgs[0]["content"] and main.REFUSAL_TEXT in msgs[0]["content"]
    assert "[document_id: doc-1 | chunk 0]" in msgs[1]["content"] and "QUESTION: What is RAG?" in msgs[1]["content"]


@pytest.mark.parametrize(
    "text, claimed, sources_needed, expected",
    [
        ("RAG answer.", ["doc-2", "made-up", "doc-2"], False, (["doc-2"], False)),
        (main.REFUSAL_TEXT, ["doc-1"], False, ([], True)),
    ],
)
def test_finalize_answer(text, claimed, sources_needed, expected):
    chunks = [main.RetrievedChunk(id=m["id"], document_id=m["metadata"]["document_id"]) for m in MATCHES]
    raw = main.Answer(answer=text, confidence=0.5, sources_needed=sources_needed, cited_document_ids=claimed)
    result = main.finalize_answer(raw, chunks)
    assert (result.cited_document_ids, result.sources_needed) == expected


@pytest.mark.parametrize("claimed", [[], ["made-up"]])
def test_uncited_answer_cites_best_chunk(claimed):
    chunks = [
        main.RetrievedChunk(id="doc-2#3", document_id="doc-2", score=0.41),
        main.RetrievedChunk(id="doc-1#0", document_id="doc-1", score=0.66),
    ]
    raw = main.Answer(answer="An answer.", confidence=1.0, sources_needed=False, cited_document_ids=claimed)
    result = main.finalize_answer(raw, chunks)
    assert (result.answer, result.cited_document_ids, result.sources_needed) == ("An answer.", ["doc-1"], False)


def test_uncited_answer_with_weak_evidence_becomes_refusal():
    chunks = [main.RetrievedChunk(id="doc-1#0", document_id="doc-1", score=0.12)]
    raw = main.Answer(answer="Paris.", confidence=1.0, sources_needed=False)
    result = main.finalize_answer(raw, chunks)
    assert (result.answer, result.confidence, result.sources_needed, result.cited_document_ids) == (
        main.REFUSAL_TEXT, 0.0, True, [])


def test_refusal_without_period_stays_uncited():
    chunks = [main.RetrievedChunk(id="doc-1#0", document_id="doc-1", score=0.9)]
    raw = main.Answer(answer=main.REFUSAL_TEXT.rstrip("."), confidence=0.0, sources_needed=False)
    result = main.finalize_answer(raw, chunks)
    assert (result.answer, result.sources_needed, result.cited_document_ids) == (main.REFUSAL_TEXT, True, [])


def test_ungrounded_answer_is_left_uncited():
    raw = main.Answer(answer="Hello.", confidence=0.5, sources_needed=True)
    result = main.finalize_answer(raw, [])
    assert (result.answer, result.cited_document_ids) == ("Hello.", [])


def test_top_k_env(monkeypatch, llm):
    fq = fake_query_factory(MATCHES)
    monkeypatch.setattr(main, "vector_query", fq)
    monkeypatch.setenv("RAG_TOP_K", "3")
    client.post("/ask", json={"question": "q"})
    assert fq.top_k == 3


def test_no_matches_refuses_without_calling_llm(monkeypatch):
    monkeypatch.setattr(main, "vector_query", fake_query_factory([]))
    monkeypatch.setattr(main, "get_client", lambda: (_ for _ in ()).throw(AssertionError("LLM called")))
    body = client.post("/ask", json={"question": "anything"}).json()
    assert body["retrieval"]["status"] == "no_matches"
    assert body["answer"]["answer"] == main.REFUSAL_TEXT and body["answer"]["confidence"] == 0.0
    assert body["tokens_used"] == 7


def test_not_configured_falls_back_flagged(monkeypatch, llm):
    def nope(q, top_k=5):
        raise PineconeNotConfigured("PINECONE_API_KEY is not set")

    monkeypatch.setattr(main, "vector_query", nope)
    body = client.post("/ask", json={"question": "hello"}).json()
    assert body["retrieval"]["status"] == "skipped_not_configured"
    assert "NOT grounded" in body["retrieval"]["note"]
    assert llm.calls[0]["messages"] == [{"role": "user", "content": "hello"}]


def test_use_rag_false_skips_retrieval(monkeypatch, llm):
    monkeypatch.setattr(main, "vector_query", lambda *a, **k: (_ for _ in ()).throw(AssertionError("retrieved")))
    body = client.post("/ask", json={"question": "hello", "use_rag": False}).json()
    assert body["retrieval"]["status"] == "skipped_disabled"
    assert body["tokens_used"] == 150


def test_retrieval_failure_is_502_and_scrubbed(monkeypatch, llm):
    def boom(q, top_k=5):
        raise RuntimeError("bad key sk-abcdefghijklmnop")

    monkeypatch.setattr(main, "vector_query", boom)
    r = client.post("/ask", json={"question": "x"})
    assert r.status_code == 502 and "sk-abcdefghijklmnop" not in r.text
    assert llm.calls == []


def test_embed_texts_records_usage(monkeypatch):
    class Resp:
        class usage:
            total_tokens = 11

        data = [type("D", (), {"embedding": [0.0]})()]

    class FakeClient:
        class embeddings:
            @staticmethod
            def create(**kw):
                return Resp()

    with embeddings.track_embedding_usage() as u:
        embeddings.embed_texts(["a"], client=FakeClient())
    assert u["tokens"] == 11
