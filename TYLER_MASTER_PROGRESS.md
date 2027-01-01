# TYLER – Master Development Progress Tracker

> **Project:** TYLER (`JARVIS Model 1`) — Private Multi-Device AI Assistant Ecosystem
> **Repository:** `D:\project\jarvis model 1`
> **Status Legend:** `NOT STARTED` | `IN PROGRESS` | `BLOCKED` | `IMPLEMENTED` | `TESTED` | `VERIFIED`
> **Rule:** A task may only be marked `VERIFIED` after its relevant automated/manual test has actually passed in this environment. Unexecuted checks are reported honestly as `NOT TESTED` / `BLOCKED`.

---

## Baseline Audit Summary (vs. Readiness Audit)
- **Confirmed P0/P1 Backend Defects:**
  1. `chat.py` streaming persistence imported nonexistent `async_session_factory` from `app.db.base` (`ImportError` silently swallowed).
  2. `chat.py` discarded `get_session_tools(session, current_user.id)` — session tools (`memory_search`, etc.) never registered or executable.
  3. `voice.py` `/voice/chat` used request-scoped `session` inside `asyncio.ensure_future(_persist())`.
  4. `voice.py` `/voice/transcribe`, `/voice/transcribe-microphone`, `/voice/synthesize` lacked authentication.
  5. `llm.py` `LLMService` mutated shared singleton `last_*` attributes across concurrent requests, ran per-request `www.google.com` / `/models` network checks, and returned identical provider chains for all `TaskType`s.
  6. `chat.py` `_stream_chat_response` buffered all tokens whenever `use_tools=True`.
  7. `voice.py` bypassed `LLMService` router (`llm.ollama.generate` / `llm.ollama.stream`).
  8. `rate_limit.py` used unbounded per-process memory and blindly trusted `X-Forwarded-For`.
  9. `search_service.py` ran synchronous `DDGS` directly on the async event loop.
  10. `tts.py` / `voice.py` returned WAV bytes from `pyttsx3` fallback labeled as MP3.
  11. `schemas/user.py` bypassed `UserPreferences` validation on `UserUpdate`; preferences were ignored in `chat.py`.
  12. `learning.py` allowed duplicate submissions to already `completed` `PracticeSession`s.
- **Toolchain Snapshot:** Python 3.11.4 (`.venv`), Node/npm, Git, Rust/Cargo (`~/.cargo/bin`), PostgreSQL 18 installed locally (`C:\Program Files\PostgreSQL\18`). `pytest`, `pypdf`, `ruff`, `docker`, `flutter`, `pio` not installed in PATH/venv.

- **Toolchain Snapshot (2026-12-28):** Python 3.11.9 in `backend\venv`; pytest 9.2.0, pytest-asyncio 1.5.0, ruff 0.17.8, pypdf 7.4.2, pyttsx3 2.99, redis 8.2.1, pgvector 0.5.1, sentence-transformers 6.3.0, and torch 2.16 CPU installed in the project environment. PostgreSQL 18 is installed locally; migration 0009 is applied and migration 0010 is a blocked pgvector head.

---

## Master Task Tracker

| Task ID | Priority | Component | Description | Status | Verification Evidence |
|---|---|---|---|---|---|
| `TYLER-001` | P0 | Inspection | Backend repository inspection & readiness audit | **VERIFIED** | Audited backend, Docker, Alembic, CI, and test files. |
| `TYLER-P0-01` | P0 | Backend DB | Fix streaming chat persistence (`AsyncSessionLocal`), partial/cancelled handling, explicit error logging | **VERIFIED** | 74-test suite passed; WebSocket sync and cancellation-related backend tests passed. |
| `TYLER-P0-02` | P0 | Backend Auth | Require auth on `/voice/transcribe` & `/voice/synthesize`, gate `/voice/transcribe-microphone` via `ENABLE_LOCAL_MIC`, add refresh token rotation (`/auth/refresh`) & startup secret validation | **VERIFIED** | Auth lifecycle, refresh reuse detection, and voice authentication tests passed. |
| `TYLER-P0-03` | P0 | Rate Limit | Redis-backed sliding-window rate limiter with bounded in-memory LRU/TTL fallback & trusted proxy CIDR/host handling | **VERIFIED** | Unit tests for trusted/untrusted proxy handling passed; Redis package installed. |
| `TYLER-P1-01` | P1 | LLM Router | Thread-safe request-isolated `LLMResult` metadata, TTL health cache, task-based routing, retries, timeouts, token/latency tracking | **VERIFIED** | 17 router/STT/voice tests passed; live Ollama `qwen2.5:3b` returned 20/20 text requests and provider health check passed. |
| `TYLER-P1-02` | P1 | AI Tools & Memory | Per-request tool registry with isolated session-bound tools, timeouts, prompt-injection fencing, atomic memory upsert (`ON CONFLICT`), async `web_search` | **VERIFIED** | 16 tool, search, streaming, and memory privacy tests passed; PostgreSQL memory-create conflict handling and isolated request registries implemented. |
| `TYLER-P1-05` | P1 | IoT + RAG | Compact IoT chat responses, persisted document chunks/search, fenced text and voice RAG, citations/source metadata, DOCX extraction, and configurable relevance threshold | **VERIFIED** | Existing migration 0009 and benchmark evidence plus Jan 1 focused integration tests for text/voice RAG, source metadata, DOCX upload, and the schema-0009 TF/lexical fallback. |
| `TYLER-RAG-01` | P1 | RAG Gap Analysis | Document existing RAG, IoT, voice, deployment, security, and testing gaps | **VERIFIED** | `RAG_IOT_GAP_ANALYSIS.md` created from repository inspection and route/migration/dependency evidence. |
| `TYLER-RAG-02` | P1 | Dense Embeddings + pgvector | Add BGE dense embeddings, pgvector migration, dense/TF/keyword hybrid retrieval, and reindex support | **BLOCKED** | BGE embedding generation, TF/lexical fallback, configurable relevance threshold, and reindex route are implemented. The ORM fallback now works with migration 0009. Migration 0010 remains blocked because local PostgreSQL lacks the `vector` extension; dense database retrieval is not verified. |
| `TYLER-P1-03` | P1 | Streaming & Voice | Non-buffering streaming chat, structured SSE events, voice router integration, WAV/MP3 normalization, non-blocking TTS, voice document RAG with source references | **VERIFIED** | Existing voice benchmarks plus Jan 1 integration coverage for fenced document context and source references in chat, voice chat, and voice SSE. |
| `TYLER-P1-04` | P1 | Schemas & Learning | Enforce `UserPreferences` in `UserUpdate`, honor user prefs & active topics in chat, block duplicate practice submissions | **VERIFIED** | Jan 1 integration tests confirm invalid preference values return 422 without changing stored preferences and repeat practice submission returns 409. |
| `TYLER-P3-01` | P3 | Cloud Infra | Production Docker Compose (PostgreSQL, Redis, Backend, Caddy HTTPS/WSS proxy), Alembic entrypoint, external Ollama config, backup/restore & security docs | **IN PROGRESS** | Compose, Caddy, secret, backup, and deployment files exist; live deployment, HTTPS/WSS, and backup/restore remain unverified. |
| `TYLER-P4-01` | P4 | Device Auth | `Device` & `DevicePairing` models + Alembic migration, pairing init/confirm/QR, list/get/heartbeat/revoke APIs, per-device revocable auth | **VERIFIED** | Device routes/models/migration are present; backend report records pairing, heartbeat, revocation, and scoped-auth integration coverage. |
| `TYLER-P5-01` | P5 | Multi-Device Sync | `device_id` + `idempotency_key` on messages, delta sync endpoints, authenticated WebSocket `/api/v1/ws/sync`, conflict/duplicate prevention | **VERIFIED** | Backend report records HTTP cursor sync and authenticated WebSocket tests; Jan 1 device-scoped chat/voice/idempotency integration test passed. |
| `TYLER-P6-01` | P6 | ESP32-S3 Watch | ESP32-S3 firmware (modular display driver, 12 watch screens, buttons, I2S mic/speaker, Wi-Fi/HTTPS/device auth/heartbeat) + Wokwi `diagram.json` + wiring & BOM (INR) | **NOT STARTED** | — |
| `TYLER-P7-01` | P7 | Flutter Companion | Flutter Android app (login, server URL, BLE scan/pair, Wi-Fi provisioning, device management, conversation/memory sync) | **NOT STARTED** | — |
| `TYLER-P8-01` | P8 | QA & Final Audit | Automated backend/API/auth/sync/device tests, performance measurements, final audit report | **NOT STARTED** | — |
