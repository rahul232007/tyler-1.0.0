"""
JARVIS - Document Service
Handles file upload, text extraction, validation, and safe temp storage.
Supports PDF, plain text, and markdown files.

Security:
- File size limits enforced
- Path traversal protection (never use user-provided filenames directly)
- Content-type validation
- Safe temp directory management
"""

from __future__ import annotations

import logging
import re
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from uuid import UUID

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

MAX_BYTES = settings.max_document_size_mb * 1024 * 1024

SUPPORTED_CONTENT_TYPES = {
    "application/pdf",
    "text/plain",
    "text/markdown",
    "text/x-markdown",
    "application/octet-stream",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown", ".docx"}


@dataclass(frozen=True)
class RAGChunk:
    document_id: UUID
    filename: str
    chunk_index: int
    text: str
    score: float


@lru_cache(maxsize=256)
def split_document_chunks(text: str, chunk_chars: int = 900, overlap: int = 120) -> tuple[str, ...]:
    """Split extracted text into overlap-bounded chunks for fast local RAG retrieval."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return ()
    chunk_chars = max(200, min(chunk_chars, 3000))
    overlap = max(0, min(overlap, chunk_chars // 3))
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_chars, len(cleaned))
        chunks.append(cleaned[start:end].strip())
        if end == len(cleaned):
            break
        start = end - overlap
    return tuple(chunk for chunk in chunks if chunk)


def rank_document_chunks(
    query: str,
    documents: list[tuple[UUID, str, str]],
    *,
    limit: int = 3,
    chunk_chars: int = 900,
) -> list[RAGChunk]:
    """Rank document chunks with local TF embeddings to avoid model/network latency."""
    from app.services.memory_service import text_similarity

    ranked: list[RAGChunk] = []
    safe_limit = max(1, min(limit, 10))
    for document_id, filename, text in documents:
        for chunk_index, chunk in enumerate(
            split_document_chunks(text, chunk_chars=chunk_chars)
        ):
            score = text_similarity(query, chunk)
            if score > 0:
                ranked.append(
                    RAGChunk(
                        document_id=document_id,
                        filename=filename,
                        chunk_index=chunk_index,
                        text=chunk,
                        score=round(score, 4),
                    )
                )
    ranked.sort(key=lambda item: (item.score, -item.chunk_index), reverse=True)
    return ranked[:safe_limit]


def build_rag_context(
    chunks: list[RAGChunk],
    *,
    max_chars: int = 3200,
) -> tuple[str, list[dict[str, str | int | float]]]:
    """Build fenced prompt context and stable source references for retrieved chunks."""
    from app.core.prompts import sanitize_untrusted_context

    budget = max(0, max_chars)
    source_refs: list[dict[str, str | int | float]] = []
    context_parts: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        citation = f"[{index}]"
        prefix = (
            f"{citation} document:{chunk.filename} "
            f"chunk:{chunk.chunk_index + 1} score:{chunk.score:.3f}\n"
        )
        remaining = budget - sum(len(part) + 2 for part in context_parts) - len(prefix)
        if remaining <= 0:
            break
        text = chunk.text[:remaining]
        source_refs.append(
            {
                "citation": citation,
                "document_id": str(chunk.document_id),
                "filename": chunk.filename,
                "chunk_index": chunk.chunk_index,
                "score": chunk.score,
            }
        )
        context_parts.append(f"{prefix}{text}")
        if len(text) < len(chunk.text):
            break

    if not context_parts:
        return "", []
    raw_context = "\n\n".join(context_parts)
    return sanitize_untrusted_context("local_rag", raw_context, budget), source_refs


def check_rag_citations(
    response: str,
    sources: list[dict[str, str | int | float]],
) -> dict[str, str | list[str]]:
    """Check citation reference IDs only; this does not verify claim support."""
    references = set(re.findall(r"\[\d+\]", response))
    valid_references = {str(source["citation"]) for source in sources}
    invalid_references = sorted(references - valid_references)

    if not sources:
        status = "no_sources"
    elif invalid_references:
        status = "invalid"
    elif not references:
        status = "uncited"
    else:
        status = "valid"
    return {
        "status": status,
        "invalid_references": invalid_references,
        "scope": "reference_ids_only",
    }


def _keyword_overlap_score(query: str, text: str) -> float:
    """Return query-term coverage for lexical retrieval."""
    from app.services.memory_service import _tokenize

    query_terms = set(_tokenize(query))
    if not query_terms:
        return 0.0
    return len(query_terms.intersection(_tokenize(text))) / len(query_terms)


async def index_document_rag_chunks(
    session,
    *,
    document,
    user_id,
    text: str,
    chunk_chars: int = 900,
) -> int:
    """Persist document chunks and TF vectors during upload."""
    from sqlalchemy import delete
    from sqlalchemy import text as sql_text

    from app.models import DocumentRAGChunk
    from app.services.embedding_service import dense_embedding_service
    from app.services.memory_service import compute_embedding

    chunks = split_document_chunks(text, chunk_chars=chunk_chars)
    dense_vectors = await dense_embedding_service.embed_batch(
        list(chunks),
        query=False,
        batch_size=16,
    )
    await session.execute(
        delete(DocumentRAGChunk).where(
            DocumentRAGChunk.document_id == document.id
        )
    )
    for chunk_index, chunk_text in enumerate(chunks):
        session.add(
            DocumentRAGChunk(
                document_id=document.id,
                user_id=user_id,
                chunk_index=chunk_index,
                text=chunk_text,
                embedding={"vector": compute_embedding(chunk_text), "model": "tfidf"},
            )
        )
    await session.flush()
    dense_available = await session.scalar(
        sql_text(
            "SELECT EXISTS ("
            "SELECT 1 FROM information_schema.columns "
            "WHERE table_name='document_rag_chunks' "
            "AND column_name='dense_embedding')"
        )
    )
    if dense_available:
        for chunk_index, vector in enumerate(dense_vectors or []):
            await session.execute(
                sql_text(
                    "UPDATE document_rag_chunks "
                    "SET dense_embedding = CAST(:vector AS vector) "
                    "WHERE document_id = :document_id "
                    "AND chunk_index = :chunk_index"
                ),
                {
                    "vector": str(vector),
                    "document_id": document.id,
                    "chunk_index": chunk_index,
                },
            )
    return len(chunks)


async def search_persisted_document_chunks(
    session,
    *,
    user_id,
    query: str,
    document_id: UUID | None = None,
    limit: int = 3,
) -> list[RAGChunk]:
    """Hybrid dense/TF/keyword rank over precomputed document chunks."""
    from sqlalchemy import select
    from sqlalchemy import text as sql_text
    from sqlalchemy.orm import joinedload

    from app.models import Document, DocumentRAGChunk
    from app.services.embedding_service import dense_embedding_service
    from app.services.memory_service import _cosine_similarity, compute_embedding

    stmt = (
        select(DocumentRAGChunk)
        .join(Document, DocumentRAGChunk.document_id == Document.id)
        .where(DocumentRAGChunk.user_id == user_id)
        .options(joinedload(DocumentRAGChunk.document))
    )
    if document_id is not None:
        stmt = stmt.where(DocumentRAGChunk.document_id == document_id)
    stmt = stmt.order_by(DocumentRAGChunk.document_id, DocumentRAGChunk.chunk_index)
    chunk_rows = list(await session.scalars(stmt))
    query_embedding = compute_embedding(query)
    dense_query = await dense_embedding_service.embed_one(query, query=True)
    ranked: list[RAGChunk] = []
    dense_by_id: dict[UUID, float] = {}

    dense_available = await session.scalar(
        sql_text(
            "SELECT EXISTS ("
            "SELECT 1 FROM information_schema.columns "
            "WHERE table_name='document_rag_chunks' "
            "AND column_name='dense_embedding')"
        )
    )
    if dense_available and dense_query:
        try:
            document_filter = (
                "AND c.document_id = :document_id"
                if document_id is not None
                else ""
            )
            params = {
                "user_id": user_id,
                "vector": str(dense_query),
                "fetch_limit": max(20, limit * 4),
            }
            if document_id is not None:
                params["document_id"] = document_id
            dense_rows = (
                await session.execute(
                    sql_text(
                        "SELECT c.id AS id "
                        "FROM document_rag_chunks c "
                        "WHERE c.user_id = :user_id "
                        "AND c.dense_embedding IS NOT NULL "
                        f"{document_filter} "
                        "ORDER BY c.dense_embedding <=> CAST(:vector AS vector) "
                        "LIMIT :fetch_limit"
                    ),
                    params,
                )
            ).all()
            for rank, row in enumerate(dense_rows):
                dense_by_id[row.id] = 1.0 - (rank / max(len(dense_rows), 1))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Dense document retrieval unavailable; using TF/keyword fallback: %s",
                type(exc).__name__,
            )

    for chunk in chunk_rows:
        embedding = chunk.embedding or {}
        vector = embedding.get("vector", {}) if isinstance(embedding, dict) else {}
        tf_score = _cosine_similarity(query_embedding, vector)
        keyword_score = _keyword_overlap_score(query, chunk.text)
        dense_score = dense_by_id.get(chunk.id, 0.0)
        score = (
            dense_score * 0.50
            + tf_score * 0.30
            + keyword_score * 0.20
        )
        if score > settings.rag_min_score:
            ranked.append(
                RAGChunk(
                    document_id=chunk.document_id,
                    filename=chunk.document.filename,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    score=round(score, 4),
                )
            )
    ranked.sort(key=lambda item: (item.score, -item.chunk_index), reverse=True)
    return ranked[: max(1, min(limit, 10))]


def validate_document(filename: str, content_type: str | None, size_bytes: int) -> None:
    """Raise ValueError for invalid/unsafe documents."""
    # Size check
    if size_bytes > MAX_BYTES:
        raise ValueError(
            f"File too large ({size_bytes / 1024 / 1024:.1f} MB). "
            f"Maximum is {settings.max_document_size_mb} MB."
        )
    if size_bytes == 0:
        raise ValueError("File is empty.")

    # Extension check (path traversal protection — use stem only)
    safe_name = Path(filename).name  # strips any directory components
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    # Content-type check (soft — browsers may send generic types)
    if content_type and content_type not in SUPPORTED_CONTENT_TYPES:
        logger.warning(
            "Unexpected content-type '%s' for document upload.", content_type
        )


def extract_text_from_pdf(data: bytes) -> str:
    """Extract text from PDF bytes using pypdf."""
    try:
        import io

        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages.append(text.strip())
        return "\n\n".join(pages)
    except ImportError as exc:
        raise RuntimeError("pypdf not installed. Run: pip install pypdf") from exc
    except Exception as exc:
        raise ValueError(f"PDF extraction failed: {type(exc).__name__}: {exc}") from exc


def extract_text_from_docx(data: bytes) -> str:
    """Extract paragraphs and table text from a size-bounded DOCX archive."""
    try:
        from docx import Document as WordDocument
        from docx.opc.exceptions import PackageNotFoundError
        from docx.table import Table
        from docx.text.paragraph import Paragraph
        from lxml.etree import XMLSyntaxError

        with zipfile.ZipFile(BytesIO(data)) as archive:
            members = archive.infolist()
            if sum(member.file_size for member in members) > MAX_BYTES * 10:
                raise ValueError("DOCX archive expands beyond the allowed size.")
            if archive.testzip() is not None:
                raise ValueError("DOCX archive is corrupt.")
            if "word/document.xml" not in archive.namelist():
                raise ValueError("DOCX archive does not contain a document.")

        document = WordDocument(BytesIO(data))
        content: list[str] = []
        for block in document.iter_inner_content():
            if isinstance(block, Paragraph):
                if block.text.strip():
                    content.append(block.text.strip())
            elif isinstance(block, Table):
                for row in block.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    if any(cells):
                        content.append(" | ".join(cells))
        return "\n".join(content)
    except ImportError as exc:
        raise RuntimeError(
            "python-docx is required to extract DOCX files."
        ) from exc
    except ValueError:
        raise
    except (
        zipfile.BadZipFile,
        OSError,
        KeyError,
        PackageNotFoundError,
        XMLSyntaxError,
    ) as exc:
        raise ValueError(f"DOCX extraction failed: {type(exc).__name__}.") from exc


def extract_text_from_bytes(
    data: bytes,
    filename: str,
    content_type: str | None = None,
) -> str:
    """
    Extract text from document bytes based on file extension.
    Returns extracted text string.
    """
    ext = Path(filename).suffix.lower()
    if ext == ".pdf" or (content_type and "pdf" in content_type):
        return extract_text_from_pdf(data)
    if ext == ".docx":
        return extract_text_from_docx(data)
    # Plain text / markdown
    try:
        return data.decode("utf-8").strip()
    except UnicodeDecodeError:
        try:
            return data.decode("latin-1").strip()
        except Exception as exc:
            raise ValueError("Cannot decode file as text.") from exc


def summarize_for_context(text: str, max_chars: int = 4000) -> str:
    """Truncate document text to fit in chat context."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n\n[Document truncated at {max_chars} characters...]"
