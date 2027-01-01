# TYLER Backend Test Report

**Date:** 2026-12-28

## Follow-up Verification (2027-01-01)

Focused backend regression run: **18 passed, 0 failed**.

Verified in this run:

- Document RAG context remains fenced and returns bounded, matching source references.
- Chat, voice chat, and voice SSE include document source metadata when RAG is enabled.
- Lexical query-term overlap contributes to retrieval ranking.
- DOCX paragraph/table extraction and authenticated document upload work.
- Document chunk and personal-memory inserts work with the current `0009` schema despite the absent pgvector columns.
- Invalid user preference values are rejected without overwriting valid settings.
- A completed practice session cannot be submitted a second time.

Commands were run from `backend\` so the existing backend test configuration was loaded:

```powershell
.\venv\Scripts\python.exe -m pytest tests\unit\test_documents.py tests\integration\test_chat_flow.py::test_document_upload_and_extraction tests\integration\test_device_sync_flow.py::test_device_scoped_chat_voice_and_idempotency tests\integration\test_auth_flow.py::test_full_auth_lifecycle tests\integration\test_learning_flow.py::test_practice_session_submission_and_weak_topics tests\integration\test_memory_privacy.py -q
```

This focused run does not verify pgvector database retrieval or the full backend suite.
`alembic check` remains blocked because the local database is at `0009` while the migration head is `0010`; migration `0010` cannot be applied until the PostgreSQL `vector` extension is installed.

## Summary

- Full backend test suite: **78 passed**, 0 failed
- Focused sync/TTS rerun: **16 passed**, 0 failed
- Alembic migration chain: migration head `0010_pgvector_dense_embeddings`
- Actual applied database revision: `0009_document_rag_chunks`
- Alembic schema drift: **No new upgrade operations detected**

## Commands Executed

```powershell
backend\venv\Scripts\python.exe -m pytest backend\tests\ -v
backend\venv\Scripts\python.exe -m pytest backend\tests\unit\test_sync_cursor.py backend\tests\unit\test_tts_fallback.py backend\tests\integration\test_device_sync_flow.py -v
backend\venv\Scripts\python.exe -m alembic heads
backend\venv\Scripts\python.exe -m alembic history
backend\venv\Scripts\python.exe -m alembic check
backend\venv\Scripts\ruff.exe check backend\app
```

## Environment Repair

Installed from the existing `backend/requirements.txt` declarations:

- pytest
- pytest-asyncio
- ruff
- redis
- pypdf
- pyttsx3

The initial combined package install encountered a temporary Windows file-lock/network interruption. A subsequent split install completed successfully.

## Verified Backend Areas

- Authentication and refresh-token rotation
- Conversation and memory isolation
- Device pairing, heartbeat, revocation, and scoped access
- HTTP cursor synchronization
- Authenticated WebSocket synchronization
- ElevenLabs/local TTS fallback and WAV/MP3 MIME handling
- Faster-Whisper English and Tamil transcription
- Learning, document, tool, rate-limit, and security unit tests

## AI Tools and Memory Verification

Command:

```powershell
backend\venv\Scripts\python.exe -m pytest backend\tests\unit\test_tools.py backend\tests\unit\test_search.py backend\tests\unit\test_chat_tool_streaming.py backend\tests\integration\test_memory_privacy.py -v
```

Result: **16 passed, 0 failed**.

Verified:

- Per-request tool registries are isolated.
- Web search and memory tools honor request preferences.
- Tool execution timeouts return structured failures.
- Chat tool streaming preserves safe fallback behavior.
- Sensitive memory privacy remains encrypted.
- Memory creation uses PostgreSQL `ON CONFLICT DO NOTHING` for the composite memory uniqueness constraint.

## IoT and RAG Verification

Verified additions:

- IoT/device chat automatically enables compact mode with a 120-token output limit.
- IoT chat disables external tools and reduces memory/RAG context for faster responses.
- Chat responses expose `iot_compact` and `rag_chunks`.
- Streaming and non-streaming device responses include `X-IoT-Compact` and `X-RAG-Chunks`.
- `/api/v1/documents/search` performs local TF-embedding RAG ranking without an external vector database.
- RAG results and document excerpts are fenced as untrusted context.
- Documents now create persisted RAG chunks and TF vectors during upload.
- Chat and `/documents/search` rank persisted PostgreSQL chunks instead of splitting full documents on each retrieval.
- Migration `0009_document_rag_chunks` was applied to the local database.
- Alembic drift check reports no new upgrade operations.

Persisted RAG latency from 100 PostgreSQL-backed retrieval runs: **1.195 ms median**, **15.317 ms maximum**.

## Schema and Migration Result

The migration chain has a single head. Alembic initially detected one model drift: `PersonalMemory` lacked the composite `ix_personal_memories_user_category` index already created by migration 0003. The SQLAlchemy model now declares that index, and `alembic check` reports no new upgrade operations.

## Phase 2 Dense Embeddings and pgvector

Verified package and model behavior:

- `sentence-transformers 6.3.0`
- `torch 2.16.0+cpu`
- `pgvector` Python package installed
- `BAAI/bge-small-en-v1.5` generated a 384-dimensional CPU embedding in 16.62-second test coverage
- Full backend suite passed: **78 passed, 0 failed**

Implemented migration `0010_pgvector_dense_embeddings` adds:

- `vector(384)` to document RAG chunks
- `vector(384)` to personal memories
- HNSW cosine indexes
- TF JSONB columns are preserved

The actual PostgreSQL migration was attempted and failed before any pgvector changes:

```text
extension "vector" is not available
```

Migration 0010 remains unapplied. This environment cannot be claimed as pgvector-tested. TF and JSONB fallback remains active.

## Phase 2 Modified Files

- `backend/app/services/embedding_service.py`
- `backend/app/services/document_service.py`
- `backend/app/services/memory_service.py`
- `backend/app/api/v1/documents.py`
- `backend/app/api/v1/memories.py`
- `backend/app/tools/tools.py`
- `backend/app/models/domain.py`
- `backend/app/core/config.py`
- `backend/alembic/versions/0010_pgvector_dense_embeddings.py`
- `backend/tests/unit/test_documents.py`
- `backend/requirements.txt`
- `docker-compose.yml`
- `docker-compose.prod.yml`

## Lint Result

Full Ruff checking reports existing findings across the backend. The changed implementation files still contain 21 findings, mostly broad-exception handling, timezone modernization, and import/style findings; no lint finding prevented the test suite from passing.
