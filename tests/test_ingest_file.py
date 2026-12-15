"""Offline tests for POST /ingest/file (no API keys, no network)."""

import pytest
from fastapi.testclient import TestClient

import main

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def fake_upsert(monkeypatch):
    calls = []

    def fake(chunks):
        calls.append(chunks)
        return len(chunks)

    monkeypatch.setattr(main, "upsert_chunks", fake)
    return calls


def post(content, name="My Notes.txt", **form):
    return client.post("/ingest/file", files={"file": (name, content, "text/plain")}, data=form)


def test_defaults_from_filename(fake_upsert):
    r = post(b"hello world")
    assert r.status_code == 200
    assert r.json() == {"document_id": "My Notes", "chunks_indexed": 1, "status": "ok"}
    meta = fake_upsert[0][0]["metadata"]
    assert meta["source"] == "My Notes.txt" and fake_upsert[0][0]["id"] == "My Notes#0"


def test_overrides_and_swagger_empty_fields(fake_upsert):
    assert post(b"hi", document_id="d1", source="s").json()["document_id"] == "d1"
    assert fake_upsert[-1][0]["metadata"]["source"] == "s"
    assert post(b"hi", document_id="", source="").json()["document_id"] == "My Notes"


def test_bom_is_stripped(fake_upsert):
    post("﻿hello".encode("utf-8"))
    assert fake_upsert[0][0]["text"] == "hello"


def test_same_chunks_as_json_ingest(fake_upsert):
    text = "word " * 1000
    post(text.encode(), name="a.txt", document_id="x", source="a.txt")
    client.post("/ingest", json={"document_id": "x", "source": "a.txt", "text": text})
    assert fake_upsert[0] == fake_upsert[1]


@pytest.mark.parametrize(
    "content,name,code",
    [
        (b"hi", "a.pdf", 400),
        (b"", "a.txt", 400),
        (b"  \n ", "a.txt", 400),
        (b"\xff\xfe\xfa bad", "a.txt", 400),
        (b"ab\x00cd", "a.txt", 400),
    ],
)
def test_rejections(content, name, code):
    assert post(content, name=name).status_code == code


def test_too_large(monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "10")
    assert post(b"x" * 11).status_code == 413
    assert post(b"x" * 10).status_code == 200


def test_missing_file_is_422():
    assert client.post("/ingest/file").status_code == 422
