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
from dataclasses import dataclass
from functools import lru_cache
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
}

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}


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
