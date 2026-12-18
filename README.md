# Week 1 v2: Minimal `/ask` Demo

This folder is the simplified class version of the Week 1 AI Engineering bootcamp demo.
Students run one final API and one small Streamlit page. The `stages/` files are optional
teaching references that show how the endpoint grows step by step.

## What Students Will Build

A typed FastAPI endpoint that accepts a question and returns:

- `answer`: a structured answer object
- `tokens_used`: token usage returned by the model provider
- `model`: the model used for the request
- `latency_ms`: how long the request took
- `cost_usd`: an estimated request cost
- `attempts`: validation and retry details for the guardrail demo

The main idea: an LLM call becomes more useful in software when it has a predictable
request shape, a predictable response shape, and observable runtime metadata.

## Quick Start

Run these commands from this `ai-eng-week1` folder:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
test -f .env || cp .env.example .env
```

Open `.env` and add your key:

```bash
OPENAI_API_KEY=sk-...
```

## Terminal 1: Start the API

```bash
source .venv/bin/activate
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Check that the API is running without spending tokens:

```bash
curl http://127.0.0.1:8000/health
```

You can also open the generated API docs:

```text
http://127.0.0.1:8000/docs
```

## Terminal 2: Start the Demo Page

```bash
source .venv/bin/activate
streamlit run demo_page.py
```

Open:

```text
http://localhost:8501
```

Use the page to ask a question, switch models, inspect the JSON response, and copy the
equivalent `curl` request.

## RAG UI: Ingest and Ask (`rag_ui.py`)

A separate minimal Streamlit page for the RAG endpoints (`demo_page.py` stays as the
guardrail demo). It calls `POST /ingest` and `POST /ask` and only renders the response:
answer, cited `document_id`s, retrieved chunk ids and scores, and a distinct warning when
the API refuses (`sources_needed` true / "I don't know based on the provided documents.").

PowerShell:

```powershell
pip install -r requirements.txt
$env:API_URL = "https://ai-eng-2n1w.onrender.com"   # optional; this is the default
streamlit run rag_ui.py
```

The API base URL can also be changed in the sidebar. Render cold starts can take a minute
(timeout is 180s). Tests: `python -m pytest tests/test_rag_ui.py`.

## Try the Guardrail Demo

Turn on **Force a bad first response to demo validation + retry** in the Streamlit page.
The API intentionally asks the model for malformed JSON on the first attempt, validates
that response with Pydantic, records the failure, and retries with structured output.

This is a small classroom-friendly example of a production habit: do not trust free-form
LLM output at the boundary of your application.

## Pinecone Vector Store

The `rag/` package adds Pinecone support (now used by `/ask`, see below):

- `rag/embeddings.py`: one `embed_texts()` / `embed_query()` helper, used for both ingest and
  query so they always share the same model (`text-embedding-3-small`, 1536 dimensions).
- `rag/vector_store.py`: `ensure_index()`, `upsert_chunks()`, `query()`, `pinecone_health()`.

Create a Pinecone index with **dimension 1536** and **cosine** metric (or call `ensure_index()`).

Pinecone has two kinds of index and the code supports both (needs `pinecone>=10`):

- **Document-schema index** (what the newer Pinecone console creates): writes go through the
  *documents API*. Your embedding is stored in the index's dense vector field.
- **Classic index** (field named `_values`): the older *vectors API*.

By default (`PINECONE_API_MODE=auto`) the app reads the index schema and picks the right API.
`GET /debug/pinecone` shows which one it chose under `api_mode`.

Environment variables (set in `.env` locally; in the Render dashboard under Environment):

| Variable | Required | Default |
|----------|----------|---------|
| `OPENAI_API_KEY` | yes | |
| `PINECONE_API_KEY` | yes | |
| `PINECONE_INDEX_NAME` | yes | |
| `PINECONE_CLOUD` | no | `aws` (only used by `ensure_index()`) |
| `PINECONE_REGION` | no | `us-east-1` (only used by `ensure_index()`) |
| `PINECONE_NAMESPACE` | no | default namespace (`__default__` when using the documents API) |
| `PINECONE_API_MODE` | no | `auto` (or force `vectors` / `documents`) |
| `PINECONE_VECTOR_FIELD` | no | only if the index has several dense vector fields: which one to use |
| `EMBEDDING_MODEL` | no | `text-embedding-3-small` (must output 1536 dims) |
| `CHUNK_SIZE` | no | `800` (characters per chunk, used by `/ingest`) |
| `MAX_UPLOAD_BYTES` | no | `1000000` (max size of a file sent to `/ingest/file`) |
| `CHUNK_OVERLAP` | no | `100` (must be smaller than `CHUNK_SIZE`) |

Check connectivity (no secrets are returned):

```bash
curl http://127.0.0.1:8000/debug/pinecone
```

## Ingest Documents (`POST /ingest`)

Chunks text with `RecursiveCharacterTextSplitter`, embeds each chunk, and upserts to Pinecone
with metadata `document_id`, `chunk_index`, `source` (and the chunk `text`). Vector ids are
`<document_id>#<chunk_index>`, so re-ingesting a document overwrites its chunks. If the new
version is shorter, leftover higher-numbered chunks from the old version remain.

```bash
curl -s -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"document_id": "doc-1", "source": "notes.txt", "text": "Your long text here..."}'
# {"document_id":"doc-1","chunks_indexed":1,"status":"ok"}
```

Empty/whitespace `text` or an empty `document_id` returns `400`. Optional `metadata` (flat
string/number/bool values) is stored on every chunk too.

## Upload a .txt File (`POST /ingest/file`)

Same chunk, embed and upsert path as `/ingest`, but you upload a plain `.txt` file instead of
pasting text. Optional form fields: `document_id` (default: filename without `.txt`) and
`source` (default: the filename). Returns the same `{document_id, chunks_indexed, status}`.

PowerShell (use `curl.exe`, because plain `curl` is an alias for something else there):

```powershell
"RAG means retrieval augmented generation." | Out-File -Encoding utf8 doc.txt
curl.exe -s -X POST http://127.0.0.1:8000/ingest/file -F "file=@doc.txt"
curl.exe -s -X POST http://127.0.0.1:8000/ingest/file -F "file=@doc.txt" -F "document_id=doc-1" -F "source=my notes"
```

Or open http://127.0.0.1:8000/docs, expand `POST /ingest/file`, click **Try it out**, choose a
file, leave the optional fields blank (or fill them) and click **Execute**.

Errors: `400` not a `.txt` name, empty file, binary data or not UTF-8 (a BOM is fine);
`413` bigger than `MAX_UPLOAD_BYTES`; `503`/`502` as for `/ingest`.

## Check Retrieval (`GET /debug/retrieve`)

Embeds `q`, searches the vector store and returns the top chunks (rank, cosine `score`,
`document_id`, `chunk_index`, `source`, `text`). It never calls the chat model and does not
touch `/ask`. Optional `top_k` (default 8, max 20). Empty `q` gives 400.

PowerShell:

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/debug/retrieve?q=What%20is%20RAG&top_k=5" | ConvertTo-Json -Depth 5
```

## RAG-Grounded `/ask`

`POST /ask` now does retrieval-augmented generation by default:
embed the question, fetch the top `RAG_TOP_K` chunks (default 8, max 20), then call the
model with a grounding prompt (`GROUNDING_PROMPT_TEMPLATE` in `main.py`): answer only from
the context, list the documents used, otherwise reply "I don't know based on the provided documents."

`answer.cited_document_ids` holds only IDs of chunks that were actually retrieved. On a refusal the
code sets `sources_needed` to `true` and leaves the list empty. If the model answers but cites
nothing valid, the code cites the document of the highest-scoring retrieved chunk (the best search
match, not something the model confirmed). If that score is below `0.25`, it returns the refusal
instead. So a grounded answer is never returned uncited.

The response gains a `retrieval` object (status, chunk ids with `document_id`, `chunk_index`,
`score`, embedding tokens/cost). `tokens_used` and `cost_usd` include the question embedding.

Behavior when retrieval is not available:

| Situation | Result |
| --- | --- |
| Pinecone env vars missing | Old ungrounded answer, flagged `retrieval.status = "skipped_not_configured"` |
| `use_rag: false` in the request | Old ungrounded answer, `skipped_disabled` |
| Pinecone/OpenAI error while retrieving | HTTP 502 (never silently ungrounded) |
| Search returns no chunks | Refusal returned without calling the chat model, `no_matches` |

PowerShell test (after ingesting a doc, e.g. one about RAG):

```powershell
$body = @{ question = "What is RAG?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 6

# Out of scope: should refuse
$body = @{ question = "Who won the 1998 football World Cup?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 6
```

## Test With Curl

Normal request:

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Retrieval-Augmented Generation in one sentence?", "model": "gpt-4o-mini"}'
```

Validation and retry demo:

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is a vector database?", "model": "gpt-4o-mini", "force_bad": true}'
```

## Instructor Flow

Use `main.py` and `demo_page.py` for the live student demo. Open the stage files only when
you want to explain how each capability was introduced:

| Stage | File | Teaching point |
|-------|------|----------------|
| 1 | `stages/stage_1_bare_ask.py` | Smallest typed `/ask`: question in, string answer out. |
| 2 | `stages/stage_2_structured_output.py` | Add a Pydantic `Answer` schema and OpenAI structured output. |
| 3 | `stages/stage_3_guardrails_and_observability.py` | Add validation retry, model selection, latency, and cost. |

Run one stage at a time if you want to teach the build-up live:

```bash
uvicorn stages.stage_1_bare_ask:app --host 127.0.0.1 --port 8000 --reload
uvicorn stages.stage_2_structured_output:app --host 127.0.0.1 --port 8000 --reload
uvicorn stages.stage_3_guardrails_and_observability:app --host 127.0.0.1 --port 8000 --reload
```

## Smoke Test

This starts the final API, checks `/health` and `/docs`, and does not call OpenAI:

```bash
source .venv/bin/activate
python smoke_test.py
```

## File Map

```text
ai-eng-week1/
├── README.md
├── main.py                         # Final API used by students
├── demo_page.py                    # Streamlit UI for the final API
├── smoke_test.py                   # No-token API startup check
├── rag/                            # Pinecone + embeddings helpers
├── requirements.txt
├── .env.example
├── .gitignore
└── stages/
    ├── stage_1_bare_ask.py
    ├── stage_2_structured_output.py
    └── stage_3_guardrails_and_observability.py
```

## Troubleshooting

- `Cannot reach http://127.0.0.1:8000`: start the API server in another terminal.
- `OPENAI_API_KEY` error: make sure `.env` exists and contains a real key.
- `Address already in use`: another server is already using port `8000`; stop it or use a different port.
- Streamlit opens but requests fail: confirm the sidebar API base URL is `http://127.0.0.1:8000`.
