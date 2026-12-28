# TYLER Backend Test Report

**Date:** 2026-12-28

## Summary

- Full backend test suite: **74 passed**, 0 failed
- Focused sync/TTS rerun: **16 passed**, 0 failed
- Alembic migration chain: **1 head**, `0008_user_scoped_idempotency`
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

## Schema and Migration Result

The migration chain has a single head. Alembic initially detected one model drift: `PersonalMemory` lacked the composite `ix_personal_memories_user_category` index already created by migration 0003. The SQLAlchemy model now declares that index, and `alembic check` reports no new upgrade operations.

## Lint Result

Full Ruff checking reports existing findings across the backend. The changed implementation files still contain 21 findings, mostly broad-exception handling, timezone modernization, and import/style findings; no lint finding prevented the test suite from passing.
