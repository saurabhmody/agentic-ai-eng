"""Minimal Streamlit UI for the live RAG API (POST /ingest and POST /ask).

The API is the source of truth: this page only sends requests and renders
responses. No retrieval, chunking or prompting happens here.

Run (PowerShell):
  $env:API_URL = "https://ai-eng-2n1w.onrender.com"   # optional, this is the default
  streamlit run rag_ui.py
"""

import os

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


def main() -> None:
    st.set_page_config(page_title="RAG demo", layout="centered")
    st.title("RAG demo: ingest and ask")

    base_url = st.sidebar.text_input("API base URL", os.environ.get("API_URL", DEFAULT_API_URL))
    st.sidebar.caption("Set the `API_URL` env var to change the default. Render cold starts can take a minute.")

    st.header("1. Ingest a document")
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


main()
