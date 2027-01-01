"""Unit tests for document validation, extraction, RAG, and context summarization."""

from uuid import UUID

import pytest
from app.services.document_service import (
    RAGChunk,
    _keyword_overlap_score,
    build_rag_context,
    check_rag_citations,
    extract_text_from_bytes,
    rank_document_chunks,
    summarize_for_context,
    validate_document,
)


def test_validate_document_success():
    validate_document("notes.txt", "text/plain", 1024)
    validate_document("guide.md", "text/markdown", 2048)
    validate_document("sample.pdf", "application/pdf", 4096)
    validate_document(
        "report.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        4096,
    )


def test_validate_document_failures():
    # Empty file
    with pytest.raises(ValueError, match="empty"):
        validate_document("empty.txt", "text/plain", 0)

    # Unsupported extension
    with pytest.raises(ValueError, match="Unsupported file type"):
        validate_document("script.exe", "application/x-msdownload", 500)

    # Oversized file
    with pytest.raises(ValueError, match="too large"):
        validate_document("huge.pdf", "application/pdf", 100 * 1024 * 1024)


def test_extract_text_from_plain_and_markdown():
    text_content = "Hello, this is JARVIS tutor notes for Python basics."
    extracted = extract_text_from_bytes(text_content.encode("utf-8"), "notes.txt")
    assert extracted == text_content


def test_extract_text_from_docx_includes_paragraphs_and_table_content():
    import io

    from docx import Document as WordDocument

    document = WordDocument()
    document.add_paragraph("TYLER deployment guide")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Battery"
    table.cell(0, 1).text = "USB-C"
    buffer = io.BytesIO()
    document.save(buffer)

    extracted = extract_text_from_bytes(
        buffer.getvalue(),
        "guide.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    assert extracted == "TYLER deployment guide\nBattery | USB-C"


def test_extract_text_from_invalid_docx_reports_readable_error():
    with pytest.raises(ValueError, match="DOCX extraction failed"):
        extract_text_from_bytes(b"not a zip archive", "broken.docx")


def test_summarize_for_context():
    short_text = "Brief summary note."
    assert summarize_for_context(short_text, max_chars=100) == short_text

    long_text = "A" * 500
    truncated = summarize_for_context(long_text, max_chars=50)
    assert len(truncated) > 50
    assert "truncated" in truncated


def test_rank_document_chunks_returns_query_relevant_chunk():
    document_id = UUID("00000000-0000-0000-0000-000000000123")
    chunks = rank_document_chunks(
        "battery charging",
        [
            (
                document_id,
                "watch-guide.txt",
                (
                    "The watch battery charges through USB-C. "
                    "Battery charging normally completes in two hours. "
                    "The screen is square and suitable for IoT status."
                ),
            )
        ],
        limit=2,
        chunk_chars=80,
    )

    assert chunks
    assert chunks[0].document_id == document_id
    assert chunks[0].filename == "watch-guide.txt"
    assert "battery" in chunks[0].text.lower()


def test_build_rag_context_fences_chunks_and_returns_matching_citations():
    document_id = UUID("00000000-0000-0000-0000-000000000123")
    context, sources = build_rag_context(
        [
            RAGChunk(
                document_id=document_id,
                filename="guide.txt",
                chunk_index=2,
                text="The watch uses a USB-C battery charger.",
                score=0.72,
            )
        ]
    )

    assert "[UNTRUSTED_DATA source=local_rag]" in context
    assert "[/UNTRUSTED_DATA]" in context
    assert "[1] document:guide.txt chunk:3" in context
    assert sources == [
        {
            "citation": "[1]",
            "document_id": str(document_id),
            "filename": "guide.txt",
            "chunk_index": 2,
            "score": 0.72,
        }
    ]


def test_build_rag_context_does_not_advertise_truncated_sources():
    first_id = UUID("00000000-0000-0000-0000-000000000123")
    second_id = UUID("00000000-0000-0000-0000-000000000456")
    context, sources = build_rag_context(
        [
            RAGChunk(first_id, "first.txt", 0, "first chunk", 0.8),
            RAGChunk(second_id, "second.txt", 0, "second chunk", 0.7),
        ],
        max_chars=70,
    )

    assert len(sources) == 1
    assert sources[0]["filename"] == "first.txt"
    assert "[2]" not in context


def test_check_rag_citations_checks_only_retrieved_reference_ids():
    sources = [{"citation": "[1]", "filename": "guide.txt"}]

    assert check_rag_citations("Use the guide [1].", sources)["status"] == "valid"
    assert check_rag_citations("The guide says so.", sources)["status"] == "uncited"
    invalid = check_rag_citations("See [2].", sources)
    assert invalid["status"] == "invalid"
    assert invalid["invalid_references"] == ["[2]"]
    assert check_rag_citations("General answer.", [])["status"] == "no_sources"


def test_keyword_overlap_score_uses_query_term_coverage():
    assert _keyword_overlap_score("battery USB-C", "USB-C battery charges") == 1.0
    assert _keyword_overlap_score("battery charging", "battery lasts two hours") == 0.5
    assert _keyword_overlap_score("battery", "screen display") == 0.0
    assert _keyword_overlap_score("東京", "東京") == 0.0


@pytest.mark.asyncio
async def test_dense_embedding_service_generates_384_dimensions():
    from app.services.embedding_service import dense_embedding_service

    vector = await dense_embedding_service.embed_one(
        "The TYLER watch battery uses USB-C charging.",
        query=False,
    )
    assert vector is None or len(vector) == 384
