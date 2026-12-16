"""Tests for rag_ui.py using Streamlit AppTest with mocked API responses."""

from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

ANSWERED = {
    "answer": {"answer": "RAG grounds answers in documents.", "confidence": 0.9,
               "sources_needed": False, "cited_document_ids": ["doc-1"]},
    "tokens_used": 120, "cost_usd": 0.0001, "model": "gpt-4o-mini", "latency_ms": 5, "attempts": [],
    "retrieval": {"status": "ok", "chunks": [{"id": "doc-1#0", "document_id": "doc-1", "chunk_index": 0, "score": 0.83}]},
}
REFUSED = {**ANSWERED, "answer": {"answer": "I don't know based on the provided documents.",
           "confidence": 0.1, "sources_needed": True, "cited_document_ids": []},
           "retrieval": {"status": "ok", "chunks": []}}


def fake_resp(status, body):
    r = MagicMock()
    r.status_code, r.json.return_value = status, body
    return r


def run(body, status=200):
    at = AppTest.from_file("../rag_ui.py", default_timeout=10).run()
    at.text_area[1].set_value("What is RAG?")
    with patch("httpx.post", return_value=fake_resp(status, body)):
        at.button[1].click().run()
    return at


def test_answer_shows_citations_and_chunks():
    at = run(ANSWERED)
    assert not at.exception and not at.warning
    assert any("Cited document_ids" in m.value and "doc-1" in m.value for m in at.markdown)
    assert at.dataframe


def test_refusal_is_a_warning():
    at = run(REFUSED)
    assert len(at.warning) == 1 and "Refused" in at.warning[0].value


def test_http_error_is_shown():
    at = run({"detail": "boom"}, status=502)
    assert at.error and "502" in at.error[0].value


def test_ingest_success():
    at = AppTest.from_file("../rag_ui.py", default_timeout=10).run()
    at.text_area[0].set_value("hello world")
    with patch("httpx.post", return_value=fake_resp(200, {"document_id": "doc-1", "chunks_indexed": 1, "status": "ok"})) as p:
        at.button[0].click().run()
    assert p.call_args.kwargs["json"]["document_id"] == "doc-1"
    assert "1 chunks indexed" in at.success[0].value
