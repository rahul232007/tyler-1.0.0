# TYLER RAG and IoT Gap Analysis

**Date:** 2026-12-28
**Scope:** Existing repository backend, RAG, device integration, voice, deployment, and requested ESP32/companion ecosystem

## 1. Repository Baseline

The repository is currently an API-only backend implementation. The React/Tauri desktop directories have been removed. The existing backend contains FastAPI, PostgreSQL/SQLAlchemy, Alembic, JWT refresh-token authentication, Redis configuration, device pairing, HTTP synchronization, WebSocket synchronization, Faster-Whisper STT, ElevenLabs/pyttsx3 TTS, an LLM provider abstraction, memory storage, document upload, and local TF-style retrieval.

The migration chain has a single head at `0009_document_rag_chunks`.

## 2. Existing Capabilities

### Backend and Authentication

- FastAPI application and versioned `/api/v1` routers.
- PostgreSQL with Alembic migrations.
- Access and refresh JWT authentication.
- Refresh-token family rotation and reuse detection.
- Password hashing and sensitive-memory Fernet encryption.
- Redis-backed rate-limit configuration.
- Per-user conversation, memory, document, device, and sync isolation.

### LLM and Voice

- Ollama, NVIDIA OpenAI-compatible, and Gemini provider adapters.
- Request-scoped provider context and task-aware provider chains.
- Ollama-first auto routing for general chat, coding, and voice.
- Streaming text chat and sentence-level voice streaming.
- Faster-Whisper STT.
- ElevenLabs MP3 synthesis and pyttsx3 WAV fallback.
- Authentication on voice endpoints.

### RAG and Knowledge Retrieval

- Uploaded PDF, TXT, Markdown, and DOCX text extraction.
- Per-user document storage.
- Per-user TF-style memory embeddings stored as JSONB.
- Semantic memory ranking based on TF cosine similarity.
- Persisted document chunks and TF embeddings through migration `0009_document_rag_chunks`.
- Upload-time chunk indexing.
- `/api/v1/documents/search` persisted-chunk search.
- Document reindex endpoint and configurable `RAG_MIN_SCORE`.
- Dense/TF/lexical ranking code with TF/lexical fallback compatible with migration `0009`.
- RAG context fenced from system instructions.
- Compact IoT/device chat mode with a 120-token output limit.
- Web search tool implemented asynchronously using DuckDuckGo.

### Device and Synchronization

- Paired device registration and revocable opaque device credentials.
- Device heartbeat and owner-scoped device management.
- Message `device_id` and user-scoped idempotency keys.
- Cursor-based HTTP delta synchronization.
- Authenticated WebSocket synchronization.
- Duplicate prevention by idempotency key.

### Deployment

- Production Docker Compose for PostgreSQL, Redis, migrate, backend, and Caddy.
- HTTPS/WSS reverse-proxy configuration.
- File-backed production secrets.
- PostgreSQL backup scripts and deployment documentation.

## 3. Critical RAG Gaps

| Gap | Current state | Required next action |
|---|---|---|
| True vector search | Migration `0010` and vector columns/HNSW indexes are implemented, but the local PostgreSQL server lacks the `vector` extension; the database remains at `0009` | Install/enable pgvector, apply migration, backfill vectors, and verify database retrieval |
| Embedding model | Configurable BGE-small dense embeddings are implemented; database storage/retrieval is not verified until pgvector is available | Verify migration and backfill against a pgvector-enabled database |
| Keyword search | Query-term overlap is included in local chunk ranking and `RAG_MIN_SCORE` is configurable; there is no PostgreSQL full-text index | Add indexed full-text search if corpus size warrants it |
| Hybrid retrieval | Weighted dense/TF/lexical ranking is implemented; current local DB uses TF/lexical fallback | Verify dense ranking after pgvector is enabled; evaluate ranking quality before tuning weights |
| Reranking | No cross-encoder or reranking stage | Add configurable lightweight reranker |
| Metadata filtering | No document type/category/time filtering | Add chunk metadata and filters |
| Relevance threshold | Configurable `RAG_MIN_SCORE` threshold is applied; no-evidence answer validation is absent | Add evaluation-backed threshold tuning and explicit no-evidence handling |
| Conversation RAG | Personal memories and conversations are not a separate indexed retrieval source | Add per-user conversation/chunk retrieval |
| Source citations | Chat responses and chat SSE expose numbered document source references; voice chat and voice SSE expose the same source metadata. Prompt asks the model to cite, but output is not validated | Add citation/claim validation and persist source metadata for idempotent response replay |
| Answer validation | No anti-hallucination verification stage | Verify claims against retrieved context or explicitly mark insufficient evidence |
| Query classification | No structured document/personal/web query classifier | Classify query intent before retrieval |
| Document formats | PDF, TXT, Markdown, and DOCX extraction are implemented and upload-tested | Add extraction support only if additional formats are needed |
| Index lifecycle | Upload-time indexing, delete cascade, and an owned-document reindex endpoint are present; no document update API | Add update/regeneration workflow if document editing is required |
| LlamaIndex | Not installed or integrated | Treat as optional; implement against existing SQLAlchemy architecture first |

## 4. Personal Knowledge Gaps

Personal memories have semantic retrieval and encryption. Missing functionality includes:

- Conversation-level semantic indexing.
- Previous-decision and study-history retrieval.
- Personal preference-aware RAG ranking.
- Separate source provenance and source scoring.
- Sensitive-memory retrieval policy with explicit per-request authorization.
- Incremental memory deletion/reindexing behavior.

## 5. Web RAG Gaps

DuckDuckGo search is implemented as an agent tool and runs off the async event loop. Missing functionality includes:

- Web-search result classification and currentness detection.
- Trusted-source allowlist or source-quality metadata.
- URL preservation and citation in chat output.
- Concurrent/result extraction and content chunking.
- Store/no-store policy for scraped web content.
- Prompt-injection isolation for scraped text.
- End-to-end web evidence to answer validation.

## 6. IoT Smartwatch Gaps

No ESP32-S3 firmware directory, Wokwi project, PlatformIO configuration, or diagram is present. No companion Flutter application is present. The backend has no smartwatch-specific query contract beyond the existing voice/chat/device APIs.

Missing firmware functions include:

- ST7789 display initialization and 240×240 UI.
- Boot, clock, Wi-Fi, battery, listening, processing, response, and error screens.
- Short, long, and double button handling.
- Coin vibration motor control and response patterns.
- MAX98357A I2S output and compatible microphone I2S capture.
- Wi-Fi provisioning and automatic reconnection.
- BLE pairing/provisioning.
- Secure secret storage.
- Backend heartbeat and WebSocket reconnect handling.
- Watch response pagination/scrolling.
- Haptic response notification.

## 7. Proposed Endpoint Gap

The requested `/api/device/*` routes are not currently needed as duplicate endpoints. Existing reusable routes are:

- Pairing: `/api/v1/devices/pairing`, `/api/v1/devices/pairing/claim`, `/api/v1/devices/pairing/{pairing_id}/approve`, `/api/v1/devices/pairing/exchange`
- Device status/management: `/api/v1/devices/`
- Heartbeat: `/api/v1/devices/heartbeat`
- Text/chat: `/api/v1/chat/`
- Voice upload: `/api/v1/voice/chat` and `/api/v1/voice/stream`
- Document knowledge: `/api/v1/documents/`
- Synchronization: `/api/v1/sync` and `/api/v1/ws/sync`

Gap: no purpose-built IoT query envelope for compact text/audio delivery or response pagination. Existing chat and voice contracts should be extended rather than replaced. Voice endpoints now accept `rag_enabled` and optional `document_id`, and return source references; the watch contract still needs end-to-end verification.

## 8. Voice-to-RAG Gap

Implemented on Jan 1, 2027:

- `/api/v1/voice/chat` and `/api/v1/voice/stream` can retrieve user-owned document chunks for a transcribed query.
- Retrieved text is fenced as untrusted context before being passed to the model.
- Voice JSON responses and SSE events include source references and chunk counts.
- Chat JSON responses and SSE events expose the same source mapping, and chat prompts request numbered citations.

Remaining voice/RAG gaps:

- Explicit query classification.
- Hybrid personal/document/web retrieval.
- Citation validation and no-evidence answer handling.
- Compact IoT response formatting.
- Watch-specific audio response metadata and interruption handling.

## 9. Security Gaps

Existing controls include user-scoped database queries, device credentials, refresh rotation, rate limiting, prompt-context fencing, secret files, and file validation.

Remaining items:

- Web and document source prompt-injection filtering is not fully enforced in a dedicated retriever.
- Citation validation is not implemented.
- Device credential and pairing endpoints need firmware-specific contract verification.
- TLS/WSS live deployment verification is not complete.
- Docker is unavailable in this environment.
- Production secret generation and live backup/restore are not executed.
- pgvector/embedding migration backups and reindex procedures are not yet designed.

## 10. Performance and Latency

The local TF RAG retrieval benchmark is far below 1 second for persisted retrieval, but end-to-end 1–3 second success is not yet proven.

The ORM now omits optional dense vector columns from inserts and returned defaults, so document chunks and memories remain writable against the current migration `0009` schema while migration `0010` is blocked.

Missing measurements:

- Text request cold/warm latency through live provider.
- STT p50/p95.
- RAG database p50/p95.
- LLM time-to-first-token p50/p95.
- TTS p50/p95.
- Full watch voice round trip.
- ESP32 audio upload and playback latency.
- Memory and battery usage.

## 11. Recommended Incremental Implementation Order

1. Enable pgvector in the local database, apply migration `0010`, and verify dense retrieval/backfill.
2. Evaluate current dense/TF/lexical retrieval; add PostgreSQL full-text indexing if warranted.
3. Add query classification and distinct personal/document/web source handling.
4. Add reranking, citation validation, and no-evidence answer behavior.
5. Define and verify the compact IoT query/audio response contract end-to-end.
6. Create ESP32-S3 firmware and Wokwi project.
7. Implement display, controls, haptics, and hardware status.
8. Implement BLE/Wi-Fi provisioning and reconnect behavior.
9. Verify watch-to-backend voice and RAG end-to-end.
10. Add the Flutter companion application.
11. Run live security, backup, HTTPS/WSS, and performance verification.

## 12. Current Recommendation

Resolve the pgvector database blocker and validate retrieval quality before adding more RAG dependencies. The backend now provides document RAG for text and voice plus source metadata, but citation validation and the complete watch contract are still missing. Keep TF/lexical fallback until pgvector-backed retrieval is proven.
