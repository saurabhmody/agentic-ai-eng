"""Week 1 v2 demo API: one compact `/ask` endpoint for the intro class.

Run:
  uvicorn main:app --host 127.0.0.1 --port 8000 --reload
"""

import logging
import os
import re
import time
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from rag.chunking import split_text
from rag.vector_store import PineconeNotConfigured, pinecone_health, query as vector_query, upsert_chunks

THIS_DIR = Path(__file__).resolve().parent
load_dotenv(THIS_DIR / ".env")
load_dotenv(THIS_DIR.parent / ".env")

logger = logging.getLogger("uvicorn.error")  # shows up in the uvicorn terminal

app = FastAPI(title="Week 1 v2 /ask Demo")
_client: OpenAI | None = None

ModelName = Literal["gpt-4o-mini", "gpt-4o", "o3-mini"]
DEFAULT_MODEL: ModelName = "gpt-4o-mini"
MODEL_PRICES_PER_1K: dict[str, tuple[float, float]] = {
    "gpt-4o": (0.0025, 0.01),
    "gpt-4o-mini": (0.00015, 0.0006),
    "o3-mini": (0.0011, 0.0044),
}


class Answer(BaseModel):
    """The model output shape we want every caller to receive."""

    answer: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    sources_needed: bool


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    model: ModelName | None = None
    force_bad: bool = False


class AttemptResult(BaseModel):
    attempt: int
    step: str
    ok: bool
    message: str
    raw_output: str | None = None
    validation_error: str | None = None


class AskResponse(BaseModel):
    answer: Answer
    tokens_used: int
    model: str
    latency_ms: int
    cost_usd: float
    attempts: list[AttemptResult]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/debug/pinecone")
def debug_pinecone() -> dict:
    """Confirm Pinecone is reachable. Reports status only, never secrets."""
    return pinecone_health()


@app.get("/debug/retrieve")
def debug_retrieve(q: str = "", top_k: int = Query(5, ge=1, le=20)) -> dict:
    """Retrieval check only: embed the question, search the vector store, return the top chunks.

    Never calls the chat LLM. Use it to verify retrieval before wiring generation.

    curl -s "http://127.0.0.1:8000/debug/retrieve?q=What+is+RAG&top_k=5"
    """
    question = q.strip()
    if not question:
        raise HTTPException(status_code=400, detail="q must not be empty")
    try:
        matches = vector_query(question, top_k=top_k)
    except PineconeNotConfigured as exc:
        raise HTTPException(status_code=503, detail=f"Vector store not configured: {exc}")
    except Exception as exc:
        logger.exception("Retrieve failed for q=%r", question[:80])
        raise HTTPException(status_code=502, detail=f"Retrieve failed: {describe_error(exc)}")

    results = []
    for rank, m in enumerate(matches, start=1):
        meta = m.get("metadata") or {}
        results.append(
            {
                "rank": rank,
                "score": m["score"],  # cosine similarity: higher = closer
                "id": m["id"],
                "document_id": meta.get("document_id"),
                "chunk_index": meta.get("chunk_index"),
                "source": meta.get("source"),
                "text": meta.get("text"),
            }
        )
    return {"query": question, "top_k": top_k, "count": len(results), "results": results}


class IngestRequest(BaseModel):
    text: str = ""
    document_id: str = ""  # empty/missing -> 400 from the handler
    source: str | None = None  # e.g. original filename
    metadata: dict[str, str | int | float | bool] | None = None


class IngestResponse(BaseModel):
    document_id: str = ""  # empty/missing -> 400 from the handler
    chunks_indexed: int
    status: str


def describe_error(exc: Exception) -> str:
    """Safe, informative one-liner: class, HTTP status (if any) and a scrubbed message."""
    parts = [type(exc).__name__]
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if status:
        parts.append(f"status={status}")
    message = re.sub(r"\s+", " ", str(exc)).strip()
    for name in ("OPENAI_API_KEY", "PINECONE_API_KEY"):  # never leak configured secrets
        secret = os.getenv(name, "").strip()
        if secret:
            message = message.replace(secret, "[redacted]")
    message = re.sub(r"(sk-|pcsk_)[A-Za-z0-9_\-]{8,}", "[redacted]", message)
    if message:
        parts.append(message[:500])
    return " | ".join(parts)


@app.post("/ingest")
def ingest(body: IngestRequest) -> IngestResponse:
    """Chunk, embed and upsert a document into Pinecone.

    Vector ids are "<document_id>#<chunk_index>", so re-ingesting a document
    overwrites its chunks instead of duplicating them.

    curl -s -X POST http://127.0.0.1:8000/ingest \
      -H "Content-Type: application/json" \
      -d '{"document_id": "doc-1", "source": "notes.txt", "text": "Your long text here..."}'
    """
    source = body.source or (body.metadata or {}).get("source") or "unknown"
    extra = {k: v for k, v in (body.metadata or {}).items() if k not in ("document_id", "chunk_index", "source", "text")}
    return ingest_text(body.document_id, body.text, str(source), extra)


def ingest_text(document_id: str, text: str, source: str, extra: dict | None = None) -> IngestResponse:
    """Shared path for /ingest and /ingest/file: validate, chunk, embed, upsert."""
    document_id = document_id.strip()
    if not document_id:
        raise HTTPException(status_code=400, detail="document_id must not be empty")
    if not text.strip():
        raise HTTPException(status_code=400, detail="text must not be empty or whitespace-only")

    try:
        pieces = split_text(text)
    except ValueError as exc:  # bad CHUNK_SIZE / CHUNK_OVERLAP config
        raise HTTPException(status_code=500, detail=str(exc))

    chunks = [
        {
            "id": f"{document_id}#{i}",
            "text": piece,
            "metadata": {**(extra or {}), "document_id": document_id, "chunk_index": i, "source": source},
        }
        for i, piece in enumerate(pieces)
    ]

    try:
        indexed = upsert_chunks(chunks)
    except PineconeNotConfigured as exc:
        raise HTTPException(status_code=503, detail=f"Vector store not configured: {exc}")
    except Exception as exc:
        logger.exception("Ingest failed for document_id=%s", document_id)  # full traceback
        raise HTTPException(status_code=502, detail=f"Ingest failed: {describe_error(exc)}")

    return IngestResponse(document_id=document_id, chunks_indexed=indexed, status="ok")


def max_upload_bytes() -> int:
    try:
        value = int(os.getenv("MAX_UPLOAD_BYTES", "1000000"))
    except ValueError:
        value = 1_000_000
    return value if value > 0 else 1_000_000


@app.post("/ingest/file")
async def ingest_file(
    file: UploadFile = File(..., description="A plain .txt file (UTF-8)"),
    document_id: str | None = Form(None, description="Defaults to the filename without .txt"),
    source: str | None = Form(None, description="Defaults to the filename"),
) -> IngestResponse:
    """Upload a plain .txt file; same chunk/embed/upsert path as /ingest.

    curl.exe -s -X POST http://127.0.0.1:8000/ingest/file -F "file=@doc.txt"
    """
    filename = Path((file.filename or "").replace("\\", "/")).name
    if not filename.lower().endswith(".txt"):
        raise HTTPException(status_code=400, detail="Only .txt files are supported (filename must end with .txt)")

    limit = max_upload_bytes()
    data = await file.read(limit + 1)  # read at most one byte over the cap
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=f"File too large: max {limit} bytes (set MAX_UPLOAD_BYTES to change)")
    if not data.strip():
        raise HTTPException(status_code=400, detail="File is empty")
    if b"\x00" in data:
        raise HTTPException(status_code=400, detail="File does not look like plain text (contains binary data)")
    try:
        text = data.decode("utf-8-sig")  # utf-8-sig strips a BOM if present
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="File is not valid UTF-8 text; re-save it as UTF-8 and try again")

    # Swagger UI sends empty strings for untouched optional fields -> treat as missing.
    doc_id = (document_id or "").strip() or filename[: -len(".txt")]
    src = (source or "").strip() or filename
    return ingest_text(doc_id, text, src)


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def compute_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    input_per_1k, output_per_1k = MODEL_PRICES_PER_1K.get(
        model, MODEL_PRICES_PER_1K[DEFAULT_MODEL]
    )
    return (prompt_tokens / 1000 * input_per_1k) + (
        completion_tokens / 1000 * output_per_1k
    )


def usage_counts(completion) -> tuple[int, int, int]:
    usage = completion.usage
    if usage is None:
        return 0, 0, 0
    return usage.total_tokens, usage.prompt_tokens, usage.completion_tokens


def call_structured_model(question: str, model: ModelName) -> tuple[Answer, int, int, int]:
    completion = get_client().chat.completions.parse(
        model=model,
        messages=[{"role": "user", "content": question}],
        response_format=Answer,
    )

    parsed = completion.choices[0].message.parsed
    if parsed is None:
        raise ValueError("Model returned no parseable structured output")

    total_tokens, prompt_tokens, completion_tokens = usage_counts(completion)
    return parsed, total_tokens, prompt_tokens, completion_tokens


def call_malformed_json_once(question: str, model: ModelName) -> tuple[str, int, int, int]:
    """Demo-only path: force one malformed response so students can see retry."""

    completion = get_client().chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": (
                    f"{question}\n\n"
                    "Reply with ONLY JSON using keys answer, confidence, sources_needed. "
                    "Set confidence to the string 'very high' instead of a number."
                ),
            }
        ],
    )

    raw = completion.choices[0].message.content or ""
    total_tokens, prompt_tokens, completion_tokens = usage_counts(completion)
    return raw, total_tokens, prompt_tokens, completion_tokens


@app.post("/ask")
def ask(body: AskRequest) -> AskResponse:
    model = body.model or DEFAULT_MODEL
    last_error: str | None = None
    attempts: list[AttemptResult] = []
    total_tokens_used = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    start = time.perf_counter()

    for attempt in range(2):
        try:
            if body.force_bad and attempt == 0:
                raw, tokens_used, prompt_tokens, completion_tokens = call_malformed_json_once(
                    body.question, model
                )
                total_tokens_used += tokens_used
                total_prompt_tokens += prompt_tokens
                total_completion_tokens += completion_tokens

                try:
                    answer = Answer.model_validate_json(raw)
                except ValidationError as exc:
                    last_error = str(exc)
                    attempts.append(
                        AttemptResult(
                            attempt=attempt + 1,
                            step="forced_bad_json",
                            ok=False,
                            message="Validation failed, so the endpoint retries with structured output.",
                            raw_output=raw,
                            validation_error=str(exc),
                        )
                    )
                    continue

                attempts.append(
                    AttemptResult(
                        attempt=attempt + 1,
                        step="forced_bad_json",
                        ok=True,
                        message="Unexpectedly passed validation.",
                        raw_output=raw,
                    )
                )
            else:
                answer, tokens_used, prompt_tokens, completion_tokens = call_structured_model(
                    body.question, model
                )
                total_tokens_used += tokens_used
                total_prompt_tokens += prompt_tokens
                total_completion_tokens += completion_tokens
                attempts.append(
                    AttemptResult(
                        attempt=attempt + 1,
                        step="structured_output",
                        ok=True,
                        message="Structured output matched the Answer schema.",
                    )
                )

            latency_ms = int((time.perf_counter() - start) * 1000)
            cost_usd = compute_cost_usd(
                model, total_prompt_tokens, total_completion_tokens
            )
            return AskResponse(
                answer=answer,
                tokens_used=total_tokens_used,
                model=model,
                latency_ms=latency_ms,
                cost_usd=round(cost_usd, 6),
                attempts=attempts,
            )
        except (ValidationError, ValueError) as exc:
            last_error = str(exc)
            attempts.append(
                AttemptResult(
                    attempt=attempt + 1,
                    step="structured_output",
                    ok=False,
                    message="Structured output failed validation.",
                    validation_error=str(exc),
                )
            )

    raise HTTPException(
        status_code=502,
        detail=f"Model response failed schema validation after retry: {last_error}",
    )
