"""Text chunking for ingest. Size/overlap come from CHUNK_SIZE / CHUNK_OVERLAP."""

import os

from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None


def get_chunk_settings() -> tuple[int, int]:
    size = _int_env("CHUNK_SIZE", DEFAULT_CHUNK_SIZE)
    overlap = _int_env("CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP)
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("CHUNK_SIZE must be > 0 and CHUNK_OVERLAP must be in [0, CHUNK_SIZE)")
    return size, overlap


def split_text(text: str) -> list[str]:
    size, overlap = get_chunk_settings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    return [c for c in splitter.split_text(text) if c.strip()]
