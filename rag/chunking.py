"""Text chunking for ingest. Size/overlap come from CHUNK_SIZE / CHUNK_OVERLAP.

Plain text is split with a recursive character splitter. Structured documents (ones with
"SECTION n. TITLE" headings, like the ETL specs) are split by section instead, and every
chunk is prefixed with "[<document title> | <section heading>]" so a short chunk (for
example one rule) still names the table/section it belongs to when it is embedded.
CREATE TABLE blocks are never split, and each one also gets a numbered field-list chunk.
"""

import os
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100
# Structured documents use a larger target so related paragraphs stay together.
STRUCTURED_CHUNK_SIZE = 1200

_SECTION_RE = re.compile(r"^SECTION\s+\d+\.\s*(.+)$", re.MULTILINE)
_CREATE_RE = re.compile(r"CREATE TABLE\s+([\w.]+)\s*\((.*?)\n\);", re.DOTALL)
_COLUMN_RE = re.compile(r"^\s{2,}([A-Z][A-Z0-9_]*)\s+[A-Z]", re.MULTILINE)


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


def _doc_title(text: str) -> str:
    for line in text.splitlines():
        s = line.strip()
        if s and not set(s) <= {"=", "-"}:
            return s
    return ""


def _field_list_chunk(table: str, body: str) -> str | None:
    cols = [m.group(1) for m in _COLUMN_RE.finditer(body) if m.group(1) != "CONSTRAINT"]
    if not cols:
        return None
    lines = [f"Complete field list of {table} ({len(cols)} fields, in column order):"]
    lines += [f"{i}. {c}" for i, c in enumerate(cols, 1)]
    return "\n".join(lines)


_SCD_RULE_RE = re.compile(r"^Rule\s+(SCD-\w+)\s+(DW\.\w+)\s+SCD Type\s+(\d)\s+attributes:\s*(.*)$", re.DOTALL)
_RULE_ID_RE = re.compile(r"^Rule\s+([\w-]+)")


def _enrich_rule(para: str) -> str:
    """Make a short rule paragraph self-describing so it embeds close to natural questions."""
    m = _SCD_RULE_RE.match(para)
    if m:
        rule, table, typ, rest = m.groups()
        meaning = (
            "history is kept: a change creates a new version (Type 2 history fields)"
            if typ == "2"
            else "no history: overwritten in place (Type 1 fields)"
        )
        head = f"SCD Type {typ} attributes | {table} | Rule {rule}: {meaning}. "
        return head + "Fields in " + table + " that are SCD Type " + typ + ": " + para.split("attributes:", 1)[1].strip()
    m = _RULE_ID_RE.match(para)
    return para


def _split_section(body: str, size: int, overlap: int) -> list[str]:
    """Keep CREATE TABLE blocks whole; pack the other paragraphs up to `size` characters."""
    pieces: list[str] = []
    pos = 0
    segments: list[tuple[str, bool]] = []
    for m in _CREATE_RE.finditer(body):
        segments.append((body[pos:m.start()], False))
        segments.append((m.group(0), True))
        field_list = _field_list_chunk(m.group(1), m.group(2))
        if field_list:
            segments.append((field_list, True))
        pos = m.end()
    segments.append((body[pos:], False))

    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    for seg, atomic in segments:
        if not seg.strip():
            continue
        if atomic:
            pieces.append(seg.strip())
            continue
        current = ""
        for para in re.split(r"\n\s*\n", seg):
            para = para.strip()
            if not para:
                continue
            if para.startswith("Rule "):
                if current:
                    pieces.append(current)
                    current = ""
                pieces.append(_enrich_rule(para))
                continue
            if len(para) > size:
                if current:
                    pieces.append(current)
                    current = ""
                pieces.extend(c for c in splitter.split_text(para) if c.strip())
            elif current and (len(current) + len(para) + 2 > size or para.startswith("Rule ")):
                # each "Rule X" paragraph starts its own chunk so it is not diluted by neighbours
                pieces.append(current)
                current = para
            else:
                current = f"{current}\n\n{para}" if current else para
        if current:
            pieces.append(current)
    return pieces


def split_structured(text: str, size: int, overlap: int) -> list[str]:
    title = _doc_title(text)
    heads = list(_SECTION_RE.finditer(text))
    chunks: list[str] = []
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        heading = h.group(0).strip()
        prefix = f"[{title} | {heading}]\n" if title else f"[{heading}]\n"
        for piece in _split_section(text[h.end():end], size, overlap):
            chunks.append(prefix + piece)
    return chunks


def split_text(text: str) -> list[str]:
    size, overlap = get_chunk_settings()
    if len(_SECTION_RE.findall(text)) >= 2:
        return split_structured(text, max(size, STRUCTURED_CHUNK_SIZE), overlap)
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    return [c for c in splitter.split_text(text) if c.strip()]
