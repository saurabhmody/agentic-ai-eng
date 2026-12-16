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
    at.text_area[-1].set_value("What is RAG?")
    with patch("httpx.post", return_value=fake_resp(status, body)):
        at.button[-1].click().run()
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



# ---- file / folder ingest helpers ----
import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rag_ui  # noqa: E402

OK = lambda doc, n=2: fake_resp(200, {"document_id": doc, "chunks_indexed": n, "status": "ok"})


def test_default_doc_id_strips_folders_and_extension():
    assert rag_ui.default_doc_id("docs/Q3 notes.txt") == "Q3 notes"
    assert rag_ui.default_doc_id("C:\\x\\a.b.txt") == "a.b"


def test_post_file_sends_multipart_and_optional_doc_id():
    with patch("httpx.post", return_value=OK("custom")) as p:
        body, err = rag_ui.post_file("http://api/", "a.txt", b"hi", "custom")
    assert err is None and body["document_id"] == "custom"
    assert p.call_args.args[0] == "http://api/ingest/file"
    assert p.call_args.kwargs["data"] == {"document_id": "custom"}
    with patch("httpx.post", return_value=OK("a")) as p:
        rag_ui.post_file("http://api", "a.txt", b"hi")
    assert p.call_args.kwargs["data"] == {}


def test_post_file_reports_api_error():
    with patch("httpx.post", return_value=fake_resp(400, {"detail": "File is empty"})):
        body, err = rag_ui.post_file("http://api", "a.txt", b"")
    assert body is None and "File is empty" in err


def test_expand_uploads_unzips_and_skips_junk():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("folder/a.txt", "A")
        z.writestr("folder/", "")
        z.writestr("__MACOSX/._a.txt", "x")
        z.writestr(".hidden", "x")
    out = rag_ui.expand_uploads([("f.zip", buf.getvalue()), ("b.txt", b"B")])
    assert [n for n, _ in out] == ["folder/a.txt", "b.txt"]


def test_ingest_files_per_file_results_and_non_txt_error():
    def fake_post(url, files, data, timeout):
        name = files["file"][0]
        return fake_resp(400, {"detail": "File is empty"}) if name == "bad.txt" else OK(name[:-4], 3)

    with patch("httpx.post", side_effect=fake_post) as p:
        rows = rag_ui.ingest_files("http://api", [("a.txt", b"x"), ("bad.txt", b""), ("img.png", b"x")])
    assert [r["status"] for r in rows] == ["ok", "error", "error"]
    assert rows[0]["document_id"] == "a" and rows[0]["chunks"] == 3
    assert "File is empty" in rows[1]["error"] and "Only .txt" in rows[2]["error"]
    assert p.call_count == 2  # the .png never hits the API


def test_server_folder_files(tmp_path):
    (tmp_path / "b.txt").write_text("B")
    (tmp_path / "a.txt").write_text("A")
    (tmp_path / "sub").mkdir()
    assert [n for n, _ in rag_ui.server_folder_files(str(tmp_path))] == ["a.txt", "b.txt"]


# ---- uploader reset after ingest ----
def test_results_persist_and_clear_button():
    at = AppTest.from_file("../rag_ui.py", default_timeout=10)
    at.session_state["folder_results"] = [
        {"file": "a.txt", "document_id": "a", "chunks": 2, "status": "ok", "error": ""}]
    at.session_state["file_result"] = "Ingested `a`: 2 chunks indexed."
    at.run()
    assert not at.exception
    assert any("1 of 1 files ingested" in s.value for s in at.success)
    clear = [b for b in at.button if b.label == "Clear results"]
    assert clear
    clear[0].click().run()
    assert "folder_results" not in at.session_state and "file_result" not in at.session_state
    assert not [b for b in at.button if b.label == "Clear results"]


def test_reset_uploaders_bumps_generation():
    class S(dict):
        pass
    fake = S()
    with patch.object(rag_ui.st, "session_state", fake):
        assert rag_ui.uploader_key("x") == "x_0"
        rag_ui.reset_uploaders()
        assert rag_ui.uploader_key("x") == "x_1"
