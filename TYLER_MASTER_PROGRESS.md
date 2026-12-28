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

- **Toolchain Snapshot (2026-12-28):** Python 3.11.9 in `backend\venv`; pytest 9.2.0, pytest-asyncio 1.5.0, ruff 0.17.8, pypdf 7.4.2, pyttsx3 2.99, and redis 8.2.1 installed in the project environment. PostgreSQL 18 is installed locally and the live migration head is `0008_user_scoped_idempotency`.

---

## Master Task Tracker

| Task ID | Priority | Component | Description | Status | Verification Evidence |
|---|---|---|---|---|---|
| `TYLER-001` | P0 | Inspection | Full repository inspection & readiness audit | **VERIFIED** | Audited all backend, frontend, Tauri, Docker, Alembic, CI, and test files. |
| `TYLER-P0-01` | P0 | Backend DB | Fix streaming chat persistence (`AsyncSessionLocal`), partial/cancelled handling, explicit error logging | **VERIFIED** | 74-test suite passed; WebSocket sync and cancellation-related backend tests passed. |
| `TYLER-P0-02` | P0 | Backend Auth | Require auth on `/voice/transcribe` & `/voice/synthesize`, gate `/voice/transcribe-microphone` via `ENABLE_LOCAL_MIC`, add refresh token rotation (`/auth/refresh`) & startup secret validation | **VERIFIED** | Auth lifecycle, refresh reuse detection, and voice authentication tests passed. |
| `TYLER-P0-03` | P0 | Rate Limit | Redis-backed sliding-window rate limiter with bounded in-memory LRU/TTL fallback & trusted proxy CIDR/host handling | **VERIFIED** | Unit tests for trusted/untrusted proxy handling passed; Redis package installed. |
| `TYLER-P1-01` | P1 | LLM Router | Thread-safe request-isolated `LLMResult` metadata, TTL health cache, task-based routing, retries, timeouts, token/latency tracking | **NOT STARTED** | — |
| `TYLER-P1-02` | P1 | AI Tools & Memory | Per-request tool registry with all 10 required tools, timeouts, prompt-injection fencing, atomic memory upsert (`ON CONFLICT`), async `web_search` | **NOT STARTED** | — |
| `TYLER-P1-03` | P1 | Streaming & Voice | Non-buffering streaming chat (early prefix detection), SSE structured events, voice router integration, WAV/MP3 normalization, non-blocking TTS | **NOT STARTED** | — |
| `TYLER-P1-04` | P1 | Schemas & Learning | Enforce `UserPreferences` in `UserUpdate`, honor user prefs & active topics in chat, block duplicate practice submissions | **NOT STARTED** | — |
| `TYLER-P2-01` | P2 | Desktop Config & Security | Runtime server URL config, remote `/health` check, Tauri v2 capabilities + CSP, secure desktop credential store, `/auth/logout` + `/auth/refresh` | **NOT STARTED** | — |
| `TYLER-P2-02` | P2 | Desktop UI | Modern dark TYLER desktop UI with all 12 screens, markdown/code chat, conversation CRUD, memory manager, voice assistant (MIME fix + interrupt), device manager | **NOT STARTED** | — |
| `TYLER-P3-01` | P3 | Cloud Infra | Production Docker Compose (PostgreSQL, Redis, Backend, Caddy HTTPS/WSS proxy), Alembic entrypoint, external Ollama config, backup/restore & security docs | **NOT STARTED** | — |
| `TYLER-P4-01` | P4 | Device Auth | `Device` & `DevicePairing` models + Alembic migration, pairing init/confirm/QR, list/get/heartbeat/revoke APIs, per-device revocable auth | **NOT STARTED** | — |
| `TYLER-P5-01` | P5 | Multi-Device Sync | `device_id` + `idempotency_key` on messages, delta sync endpoints, authenticated WebSocket `/api/v1/ws/sync`, conflict/duplicate prevention | **NOT STARTED** | — |
| `TYLER-P6-01` | P6 | ESP32-S3 Watch | ESP32-S3 firmware (modular display driver, 12 watch screens, buttons, I2S mic/speaker, Wi-Fi/HTTPS/device auth/heartbeat) + Wokwi `diagram.json` + wiring & BOM (INR) | **NOT STARTED** | — |
| `TYLER-P7-01` | P7 | Flutter Companion | Flutter Android app (login, server URL, BLE scan/pair, Wi-Fi provisioning, device management, conversation/memory sync) | **NOT STARTED** | — |
| `TYLER-P8-01` | P8 | QA & Final Audit | Automated unit/API/auth/sync/device tests, frontend lint/build, Cargo check, performance measurements, final audit report | **NOT STARTED** | — |
