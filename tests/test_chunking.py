"""Offline tests for structure-aware chunking of the ETL docs."""

from rag.chunking import split_text

DOC = """TITLE DOC
=====

SECTION 1. TABLES

CREATE TABLE DW.T1 (
    A_SK    NUMERIC(18) NOT NULL,
    B_NAME  VARCHAR(5),
    CONSTRAINT PK_T1 PRIMARY KEY (A_SK)
);

SECTION 2. RULES

Rule R-1 DW.T1 type 2 attributes: B_NAME.

Rule R-2 DW.T1 type 1 attributes: A_SK.
"""


def test_chunks_carry_title_and_section_prefix():
    chunks = split_text(DOC)
    assert all(c.startswith("[TITLE DOC | SECTION ") for c in chunks)


def test_field_list_chunk_excludes_constraints():
    fl = next(c for c in split_text(DOC) if "Complete field list of DW.T1" in c)
    assert "(2 fields" in fl and "1. A_SK" in fl and "2. B_NAME" in fl and "CONSTRAINT" not in fl


def test_each_rule_is_its_own_chunk():
    rules = [c for c in split_text(DOC) if "Rule R-" in c]
    assert len(rules) == 2


def test_plain_text_still_uses_plain_splitter():
    assert split_text("hello world") == ["hello world"]


def test_partial_answers_never_report_high_confidence():
    import main

    chunk = main.RetrievedChunk(id="d#0", document_id="d", chunk_index=0, score=0.8)
    mixed = main.Answer(answer=f"{main.REFUSAL_TEXT} Fields: A, B", confidence=1.0, sources_needed=False, cited_document_ids=["d"])
    assert main.finalize_answer(mixed, [chunk]).confidence <= 0.3
    partial = main.Answer(answer="Some fields", confidence=0.95, sources_needed=True, cited_document_ids=["d"])
    assert main.finalize_answer(partial, [chunk]).confidence == main.PARTIAL_CONFIDENCE_CAP


def test_scd_rules_are_self_describing_chunks():
    doc = DOC + "\nRule SCD-C1 DW.DIM_CUSTOMER SCD Type 2 attributes: LAST_NAME, CITY_NAME. A change creates a new version.\n"
    c = next(x for x in split_text(doc) if "SCD-C1" in x)
    assert "SCD Type 2 attributes | DW.DIM_CUSTOMER" in c and "history" in c and "LAST_NAME" in c
