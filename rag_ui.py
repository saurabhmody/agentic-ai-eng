"""Minimal Streamlit UI for the live RAG API (POST /ingest and POST /ask).

The API is the source of truth: this page only sends requests and renders
responses. No retrieval, chunking or prompting happens here.

Run (PowerShell):
  $env:API_URL = "https://ai-eng-2n1w.onrender.com"   # optional, this is the default
  streamlit run rag_ui.py
"""

import io
import os
import re
import zipfile
from pathlib import Path

import httpx
import streamlit as st

DEFAULT_API_URL = "https://ai-eng-2n1w.onrender.com"
REFUSAL_TEXT = "I don't know based on the provided documents."
# Render free instances sleep; a cold start can take 60s+ before the first reply.
TIMEOUT = httpx.Timeout(180.0, connect=60.0)


def call_api(base_url: str, path: str, payload: dict) -> tuple[int, dict | None, str | None]:
    """POST JSON. Returns (status, json_or_None, error_message_or_None)."""
    url = f"{base_url.rstrip('/')}{path}"
    try:
        resp = httpx.post(url, json=payload, timeout=TIMEOUT)
    except httpx.TimeoutException:
        return 0, None, (
            f"Timed out calling {url}. If the API is on Render's free tier it may be "
            "waking from sleep; wait a minute and try again."
        )
    except httpx.HTTPError as exc:
        return 0, None, f"Could not reach {url}: {type(exc).__name__}: {exc}"
    try:
        data = resp.json()
    except ValueError:
        return resp.status_code, None, f"HTTP {resp.status_code}: non-JSON response: {resp.text[:300]}"
    if resp.status_code >= 400:
        detail = data.get("detail", data) if isinstance(data, dict) else data
        return resp.status_code, data, f"HTTP {resp.status_code}: {detail}"
    return resp.status_code, data, None


def is_refusal(answer: dict) -> bool:
    text = (answer.get("answer") or "").strip()
    return bool(answer.get("sources_needed")) or text == REFUSAL_TEXT


def render_ask(data: dict) -> None:
    answer = data.get("answer") or {}
    if is_refusal(answer):
        st.warning(
            f"**Refused: not enough information in the ingested documents.**\n\n"
            f"{answer.get('answer', '')}"
        )
    else:
        st.success(answer.get("answer", ""))

    cols = st.columns(4)
    cols[0].metric("Confidence", str(answer.get("confidence", "-")))
    cols[1].metric("sources_needed", str(answer.get("sources_needed", "-")))
    cols[2].metric("Tokens", str(data.get("tokens_used", "-")))
    cols[3].metric("Cost (USD)", f"{data.get('cost_usd', 0):.6f}" if "cost_usd" in data else "-")

    cited = answer.get("cited_document_ids") or []
    st.markdown("**Cited document_ids:** " + (", ".join(f"`{c}`" for c in cited) if cited else "_none_"))

    retrieval = data.get("retrieval") or {}
    chunks = retrieval.get("chunks") or []
    st.markdown(f"**Retrieved chunks** (status: `{retrieval.get('status', '-')}`)")
    if chunks:
        st.dataframe(
            [
                {
                    "chunk id": c.get("id"),
                    "document_id": c.get("document_id"),
                    "chunk_index": c.get("chunk_index"),
                    "score": c.get("score"),
                }
                for c in chunks
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption(retrieval.get("note") or "No chunks retrieved.")

    with st.expander("Raw JSON"):
        st.json(data)


def default_doc_id(filename: str) -> str:
    """Filename without folders or extension: 'docs/Q3 notes.txt' -> 'Q3 notes'."""
    return Path(filename.replace("\\", "/")).stem


def post_file(base_url: str, filename: str, data: bytes, document_id: str | None = None) -> tuple[dict | None, str | None]:
    """POST one file to /ingest/file (multipart). Returns (json, error)."""
    url = f"{base_url.rstrip('/')}/ingest/file"
    form = {"document_id": document_id} if document_id else {}
    try:
        resp = httpx.post(url, files={"file": (Path(filename.replace("\\", "/")).name, data, "text/plain")},
                          data=form, timeout=TIMEOUT)
    except httpx.TimeoutException:
        return None, "Timed out (the API may be waking from sleep; try again in a minute)"
    except httpx.HTTPError as exc:
        return None, f"Could not reach {url}: {type(exc).__name__}: {exc}"
    try:
        body = resp.json()
    except ValueError:
        return None, f"HTTP {resp.status_code}: non-JSON response: {resp.text[:200]}"
    if resp.status_code >= 400:
        detail = body.get("detail", body) if isinstance(body, dict) else body
        return None, f"HTTP {resp.status_code}: {detail}"
    return body, None


def expand_uploads(files: list[tuple[str, bytes]]) -> list[tuple[str, bytes]]:
    """Expand .zip archives into their members; other files pass through unchanged."""
    out: list[tuple[str, bytes]] = []
    for name, data in files:
        if not name.lower().endswith(".zip"):
            out.append((name, data))
            continue
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for info in zf.infolist():
                    base = Path(info.filename).name
                    if info.is_dir() or base.startswith(".") or "__MACOSX" in info.filename:
                        continue
                    out.append((info.filename, zf.read(info)))
        except zipfile.BadZipFile:
            out.append((name, b""))  # surfaces as a per-file error below
    return out


def ingest_files(base_url: str, files: list[tuple[str, bytes]], on_progress=None) -> list[dict]:
    """Ingest each file via the API; doc_id = filename without extension. One row per file."""
    rows = []
    for i, (name, data) in enumerate(files):
        doc_id = default_doc_id(name)
        if on_progress:
            on_progress(i, len(files), name)
        if not name.lower().endswith(".txt"):
            rows.append({"file": name, "document_id": doc_id, "chunks": 0, "status": "error",
                         "error": "Only .txt files are supported"})
            continue
        body, err = post_file(base_url, name, data)
        if err:
            rows.append({"file": name, "document_id": doc_id, "chunks": 0, "status": "error", "error": err})
        else:
            rows.append({"file": name, "document_id": body.get("document_id", doc_id),
                         "chunks": body.get("chunks_indexed", 0), "status": "ok", "error": ""})
    return rows


def server_folder_files(folder: str) -> list[tuple[str, bytes]]:
    return [(p.name, p.read_bytes()) for p in sorted(Path(folder).expanduser().iterdir()) if p.is_file()]


def render_results(rows: list[dict]) -> None:
    ok = [r for r in rows if r["status"] == "ok"]
    st.dataframe(rows, hide_index=True, width="stretch")
    summary = f"{len(ok)} of {len(rows)} files ingested, {sum(r['chunks'] for r in ok)} chunks total."
    (st.success if len(ok) == len(rows) and rows else st.warning)(summary)


def uploader_key(name: str) -> str:
    """Widget key that changes whenever the uploaders are reset."""
    return f"{name}_{st.session_state.get('uploader_gen', 0)}"


def reset_uploaders() -> None:
    """Bump the generation so file_uploader/text_input widgets are recreated empty."""
    st.session_state["uploader_gen"] = st.session_state.get("uploader_gen", 0) + 1


def clear_results() -> None:
    st.session_state.pop("file_result", None)
    st.session_state.pop("folder_results", None)


def ingest_section(base_url: str) -> None:
    tab_text, tab_file, tab_folder = st.tabs(["Paste text", "Upload a file", "Upload a folder"])

    with tab_text:
        with st.form("ingest_form"):
            document_id = st.text_input("document_id", "doc-1")
            text = st.text_area("Text to ingest", height=160)
            ingest_clicked = st.form_submit_button("Ingest")
        if ingest_clicked:
            if not document_id.strip() or not text.strip():
                st.error("Both document_id and text are required.")
            else:
                with st.spinner("Calling /ingest (may take a while on a cold start)..."):
                    _, data, err = call_api(
                        base_url, "/ingest", {"document_id": document_id.strip(), "text": text, "source": "streamlit-ui"}
                    )
                if err:
                    st.error(err)
                else:
                    st.success(f"Ingested `{data.get('document_id')}`: {data.get('chunks_indexed')} chunks indexed.")

    with tab_file:
        with st.form("ingest_file_form"):
            up = st.file_uploader("A .txt file", type=["txt"], key=uploader_key("single_file"))
            custom_id = st.text_input("document_id (optional)", "", key=uploader_key("single_doc_id"),
                                      help="Leave blank to use the filename without its extension.")
            file_clicked = st.form_submit_button("Ingest file")
        if file_clicked:
            if up is None:
                st.error("Choose a .txt file first.")
            else:
                with st.spinner("Calling /ingest/file..."):
                    body, err = post_file(base_url, up.name, up.getvalue(), custom_id.strip() or None)
                if err:
                    st.error(err)
                else:
                    st.session_state["file_result"] = (
                        f"Ingested `{body.get('document_id')}`: {body.get('chunks_indexed')} chunks indexed.")
                    reset_uploaders()  # fresh uploader, so the browse button is back
                    st.rerun()
        if "file_result" in st.session_state:
            st.success(st.session_state["file_result"])

    with tab_folder:
        st.caption(
            "This page runs on the server, so it can't read folders on your computer. "
            "Open your folder, select all its .txt files (Ctrl+A) and drop them below, "
            "or drop a .zip of the folder. Each file's document_id is its filename without extension."
        )
        with st.form("ingest_folder_form"):
            ups = st.file_uploader("Files from a folder (.txt or .zip)", type=["txt", "zip"],
                                   accept_multiple_files=True, key=uploader_key("folder_files"))
            folder_clicked = st.form_submit_button("Ingest all")
        if folder_clicked:
            if not ups:
                st.error("Choose at least one file.")
            else:
                files = expand_uploads([(u.name, u.getvalue()) for u in ups])
                bar = st.progress(0.0)
                rows = ingest_files(base_url, files, lambda i, n, name: bar.progress(i / n, text=f"{name} ({i + 1}/{n})"))
                bar.empty()
                st.session_state["folder_results"] = rows
                reset_uploaders()  # fresh uploader, so the browse button is back
                st.rerun()
        if "folder_results" in st.session_state:
            render_results(st.session_state["folder_results"])

        if os.environ.get("ALLOW_SERVER_FOLDER") == "1":
            with st.form("ingest_server_folder_form"):
                path = st.text_input("Folder path on the machine running this app")
                path_clicked = st.form_submit_button("Ingest folder path")
            if path_clicked:
                try:
                    files = server_folder_files(path)
                except OSError as exc:
                    st.error(f"Can't read that folder: {exc}")
                else:
                    if files:
                        st.session_state["folder_results"] = ingest_files(base_url, files)
                        st.rerun()
                    else:
                        st.error("No files in that folder.")
        else:
            st.caption("Running locally? Set `ALLOW_SERVER_FOLDER=1` to also enable typing a folder path.")


def main() -> None:
    st.set_page_config(page_title="RAG demo", layout="centered")
    st.title("RAG demo: ingest and ask")

    base_url = st.sidebar.text_input("API base URL", os.environ.get("API_URL", DEFAULT_API_URL))
    st.sidebar.caption("Set the `API_URL` env var to change the default. Render cold starts can take a minute.")

    st.header("1. Ingest documents")
    ingest_section(base_url)
    if "file_result" in st.session_state or "folder_results" in st.session_state:
        st.button("Clear results", on_click=clear_results)

    st.header("2. Ask a question")
    with st.form("ask_form"):
        question = st.text_area("Question", height=100)
        ask_clicked = st.form_submit_button("Ask", type="primary")
    if ask_clicked:
        if not question.strip():
            st.error("Enter a question.")
        else:
            with st.spinner("Calling /ask (may take a while on a cold start)..."):
                _, data, err = call_api(base_url, "/ask", {"question": question.strip()})
            if err:
                st.error(err)
            else:
                render_ask(data)


if __name__ == "__main__":
    main()
