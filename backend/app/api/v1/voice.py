"""
TYLER / JARVIS - Voice Pipeline Endpoints
Pipeline: Client Audio Upload -> Faster-Whisper STT -> Centralized LLM Router -> TTS -> Audio Response.
All processing endpoints require authentication; host-microphone capture is disabled unless ENABLE_LOCAL_MIC=true.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
from datetime import datetime, timezone
from uuid import UUID

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from app.api.dependencies import CurrentUser, CurrentUserOrDevice, DatabaseSession
from app.api.v1.chat import _get_owned_conversation, _track_bg_task
from app.core.config import get_settings
from app.core.prompts import build_voice_system_prompt
from app.db.session import AsyncSessionLocal
from app.models import Conversation, Message
from app.services.document_service import (
    build_rag_context,
    check_rag_citations,
    search_persisted_document_chunks,
)
from app.services.llm import LLMCallContext, TaskType, get_llm_service
from app.services.memory_service import get_relevant_memories
from app.services.stt import (
    MAX_AUDIO_BYTES,
    stt_service,
    validate_audio_content_type,
)
from app.services.tts import tts_service

logger = logging.getLogger(__name__)
settings = get_settings()
router = APIRouter(prefix="/voice", tags=["Voice"])


async def _persist_voice_turn(
    *,
    conversation_id: UUID,
    user_id: UUID,
    response_text: str,
    provider: str,
    device_id: UUID | None = None,
    idempotency_key: str | None = None,
) -> None:
    """Persist the assistant response using a dedicated background database session."""
    try:
        async with AsyncSessionLocal() as bg_session:
            bg_session.add(
                Message(
                    conversation_id=conversation_id,
                    user_id=user_id,
                    role="assistant",
                    content=response_text,
                    model_provider=provider,
                    device_id=device_id,
                    idempotency_key=idempotency_key,
                )
            )
            await bg_session.execute(
                update(Conversation)
                .where(Conversation.id == conversation_id)
                .values(updated_at=datetime.now(timezone.utc))
            )
            await bg_session.commit()
    except Exception:
        logger.error(
            "Voice DB persistence failed for conversation %s",
            conversation_id,
            exc_info=True,
        )


async def _check_voice_idempotency(
    session, user_id: UUID, idempotency_key: str | None
) -> None:
    if not idempotency_key:
        return
    if len(idempotency_key) < 8 or len(idempotency_key) > 128:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="idempotency_key must be between 8 and 128 characters.",
        )
    existing = await session.scalar(
        select(Message.id)
        .where(
            Message.user_id == user_id,
            Message.idempotency_key == idempotency_key,
        )
    )
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A request with this idempotency key has already been processed.",
        )


async def _commit_voice_user_message(session) -> None:
    try:
        await session.commit()
    except IntegrityError as exc:
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This idempotency key has already been used.",
        ) from exc
@router.get("/status")
async def voice_status() -> dict[str, object]:
    """Report voice pipeline capabilities without exposing secrets."""
    return {
        "status": "ready",
        "local_processing": True,
        "local_mic_enabled": settings.enable_local_mic,
        "model": settings.whisper_model_size,
        "supported_languages": ["auto", "en", "ta"],
        "tts_configured": tts_service.is_configured(),
        "tts_elevenlabs_configured": tts_service.is_elevenlabs_configured(),
        "tts_local_available": tts_service.is_local_available(),
        "tts_model": settings.elevenlabs_model_id,
        "tts_voice_id": settings.elevenlabs_voice_id[:6] + "..."
        if tts_service.is_elevenlabs_configured()
        else None,
    }


@router.post("/transcribe")
async def transcribe_audio(
    current_user: CurrentUser,
    audio_file: UploadFile = File(...),
    language: str = Form("auto"),
) -> dict[str, object]:
    """Transcribe uploaded audio for an authenticated user."""
    if not audio_file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Audio file is required."
        )

    contents = await audio_file.read()
    if not contents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Audio file is empty."
        )

    if len(contents) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Audio file is too large (max {MAX_AUDIO_BYTES // 1024 // 1024} MB).",
        )

    try:
        validate_audio_content_type(audio_file.content_type)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    try:
        result = await stt_service.transcribe_bytes_async(contents, language=language)
        return {
            "text": result["text"],
            "language": result.get("language"),
            "language_probability": result.get("language_probability"),
            "duration": result.get("duration"),
            "segments": result.get("segments", []),
        }
    except Exception as exc:
        logger.error("Transcription failed for user %s: %s", current_user.id, type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Audio transcription failed.",
        ) from exc


@router.post("/transcribe-microphone")
async def transcribe_microphone(
    current_user: CurrentUser,
    duration_seconds: float = Form(5.0),
    language: str = Form("auto"),
) -> dict[str, object]:
    """Record server microphone locally (disabled by default in cloud environments)."""
    if not settings.enable_local_mic:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Server-side microphone capture is disabled. Upload client audio instead.",
        )

    if duration_seconds <= 0 or duration_seconds > 300:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Duration must be between 1 and 300 seconds.",
        )

    try:
        result = await asyncio.to_thread(
            stt_service.record_microphone,
            duration_seconds=duration_seconds,
            language=language,
        )
        return {
            "text": result["text"],
            "language": result.get("language"),
            "language_probability": result.get("language_probability"),
            "duration": result.get("duration"),
        }
    except Exception as exc:
        logger.error("Microphone transcription failed for user %s: %s", current_user.id, type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Microphone transcription failed.",
        ) from exc


@router.post("/synthesize")
async def synthesize_speech(
    current_user: CurrentUser,
    text: str = Form(...),
    language: str = Form("auto"),
) -> Response:
    """Synthesize text into speech audio bytes for an authenticated user."""
    if not text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Text cannot be empty."
        )

    if not tts_service.is_configured():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Text-to-speech synthesis is not available on this server.",
        )

    try:
        tts_res = await tts_service.generate_audio_with_format(
            text=text, language=language
        )
        return Response(
            content=tts_res.audio_bytes,
            media_type=tts_res.media_type,
            headers={"X-Audio-Format": tts_res.audio_format},
        )
    except RuntimeError as exc:
        logger.warning("Direct synthesis unavailable for user %s: %s", current_user.id, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Text-to-speech synthesis is currently unavailable.",
        ) from exc
    except Exception as exc:
        logger.error("Direct synthesis failed for user %s: %s", current_user.id, type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Speech synthesis failed.",
        ) from exc


@router.post("/chat")
async def voice_chat(
    current_user: CurrentUserOrDevice,
    session: DatabaseSession,
    http_request: Request,
    audio_file: UploadFile = File(...),
    conversation_id: str | None = Form(default=None),
    language: str = Form("auto"),
    idempotency_key: str | None = Form(default=None),
    rag_enabled: bool = Form(default=False),
    document_id: UUID | None = Form(default=None),
) -> dict[str, object]:
    """
    Authenticated voice pipeline:
    Faster-Whisper STT -> Centralized LLM Router (max_tokens=120) -> TTS -> Async DB persistence.
    """
    await _check_voice_idempotency(session, current_user.id, idempotency_key)
    device_id = getattr(http_request.state, "auth_device_id", None)
    if not audio_file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Audio file is required."
        )

    contents = await audio_file.read()
    if not contents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Audio file is empty."
        )

    if len(contents) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Audio file exceeds maximum size ({MAX_AUDIO_BYTES // 1024 // 1024} MB).",
        )

    try:
        validate_audio_content_type(audio_file.content_type)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    t_request_start = time.time()

    # Step 1: STT
    t0_stt = time.time()
    try:
        stt_result = await stt_service.transcribe_bytes_async(
            contents, language=language
        )
    except Exception as exc:
        logger.error("Voice chat STT failure: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Transcription failed.",
        ) from exc

    t_stt_end = time.time()
    stt_latency_ms = round((t_stt_end - t0_stt) * 1000, 2)
    transcription = (stt_result.get("text") or "").strip()
    detected_lang = stt_result.get("language") or language or "auto"

    if not transcription:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No speech was detected in the supplied audio.",
        )

    # Step 2: Conversation lookup/creation
    conversation: Conversation | None = None
    if conversation_id:
        try:
            parsed_id = UUID(conversation_id)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid conversation_id.",
            ) from exc
        conversation = await _get_owned_conversation(
            session, current_user.id, parsed_id
        )
        if conversation is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found."
            )

    prefs = current_user.preferences or {}
    pref_provider = prefs.get("provider_preference")
    provider_override = (
        pref_provider if pref_provider and pref_provider != "auto" else None
    )
    memory_enabled = bool(prefs.get("memory_enabled", True))

    if conversation is None:
        title = (
            transcription[:40]
            if len(transcription) <= 40
            else transcription[:37] + "..."
        )
        conversation = Conversation(
            user_id=current_user.id,
            title=title,
            model_provider=provider_override or "auto",
        )
        session.add(conversation)
        await session.flush()
        await session.refresh(conversation)

    # Step 3: Minimal memory fetch
    relevant_memories = []
    if memory_enabled:
        relevant_memories = await get_relevant_memories(
            session=session,
            user_id=current_user.id,
            query_text=transcription,
            limit=2,
            include_sensitive=False,
        )

    # Step 4: Compact voice system prompt
    system_prompt = build_voice_system_prompt(
        user_name=current_user.display_name,
        top_memories=relevant_memories,
    )
    rag_sources: list[dict[str, str | int | float]] = []
    rag_requested = rag_enabled or document_id is not None
    if rag_requested:
        rag_chunks = await search_persisted_document_chunks(
            session,
            user_id=current_user.id,
            query=transcription,
            document_id=document_id,
            limit=2,
        )
        if rag_chunks:
            rag_context, rag_sources = build_rag_context(rag_chunks, max_chars=900)
            system_prompt += (
                rag_context
                + " Use relevant document evidence in the spoken answer. "
                "Do not claim facts unsupported by this context."
            )
        else:
            system_prompt += (
                " No relevant uploaded-document passages were found. Do not imply "
                "that an answer is supported by uploaded documents. If you answer "
                "from general knowledge, say that no relevant document source was found."
            )

    session.add(
        Message(
            conversation_id=conversation.id,
            user_id=current_user.id,
            role="user",
            content=transcription,
            model_provider=None,
            device_id=device_id,
            idempotency_key=idempotency_key,
        )
    )
    await _commit_voice_user_message(session)

    # Step 5: Centralized LLM Router generation (capped at 120 tokens)
    t0_llm = time.time()
    llm = get_llm_service()
    llm_ctx = LLMCallContext()
    try:
        response_text = await llm.generate(
            prompt=transcription,
            system=system_prompt,
            task_type=TaskType.VOICE.value,
            provider_override=provider_override,
            max_tokens=120,
            context=llm_ctx,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.error("Voice chat LLM failure: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="AI response failed.",
        ) from exc

    t_llm_end = time.time()
    llm_latency_ms = round((t_llm_end - t0_llm) * 1000, 2)
    provider = llm_ctx.provider_used or "unknown"
    model_name = llm_ctx.model_used or "unknown"

    # Step 6: TTS Synthesis with accurate format metadata
    t0_tts = time.time()
    audio_b64: str | None = None
    audio_format: str | None = None
    audio_status = "unavailable"
    tts_error: str | None = None

    if tts_service.is_configured():
        try:
            tts_res = await tts_service.generate_audio_with_format(
                text=response_text,
                language=detected_lang,
            )
            if tts_res.audio_bytes:
                audio_b64 = base64.b64encode(tts_res.audio_bytes).decode("utf-8")
                audio_format = tts_res.audio_format
                audio_status = "ready"
        except Exception as exc:
            tts_error = type(exc).__name__
            logger.warning("Voice chat TTS synthesis failed: %s", type(exc).__name__)

    t_tts_end = time.time()
    tts_latency_ms = round((t_tts_end - t0_tts) * 1000, 2)
    total_latency_ms = round((t_tts_end - t_request_start) * 1000, 2)

    conv_id = conversation.id
    await session.commit()
    _track_bg_task(
        _persist_voice_turn(
            conversation_id=conv_id,
            user_id=current_user.id,
            response_text=response_text,
            provider=provider,
            device_id=device_id,
            idempotency_key=idempotency_key,
        )
    )

    return {
        "text": response_text,
        "audio": audio_b64,
        "audio_status": audio_status,
        "audio_format": audio_format,
        "transcription": transcription,
        "language": detected_lang,
        "language_probability": stt_result.get("language_probability"),
        "conversation_id": conv_id,
        "provider": provider,
        "model": model_name,
        "rag_chunks": len(rag_sources),
        "rag_sources": rag_sources,
        "rag_status": (
            "sources_found"
            if rag_sources
            else ("no_relevant_sources" if rag_requested else "disabled")
        ),
        "citation_validation": check_rag_citations(response_text, rag_sources),
        "tts_error": tts_error if settings.debug else None,
        "latency": {
            "total_ms": total_latency_ms,
            "stt_ms": stt_latency_ms,
            "llm_ms": llm_latency_ms,
            "tts_ms": tts_latency_ms,
        },
    }


@router.post("/stream")
async def voice_stream(
    current_user: CurrentUserOrDevice,
    session: DatabaseSession,
    http_request: Request,
    audio_file: UploadFile = File(...),
    conversation_id: str | None = Form(default=None),
    language: str = Form("auto"),
    idempotency_key: str | None = Form(default=None),
    rag_enabled: bool = Form(default=False),
    document_id: UUID | None = Form(default=None),
) -> StreamingResponse:
    """
    Sentence-level streaming voice pipeline:
    - Transcribes audio locally with Faster-Whisper
    - Streams LLM tokens immediately through centralized LLM router
    - Synthesizes sentence TTS concurrently via queue so TTS never blocks token streaming
    - Persists turn in an isolated AsyncSessionLocal background task
    """
    await _check_voice_idempotency(session, current_user.id, idempotency_key)
    device_id = getattr(http_request.state, "auth_device_id", None)
    if not audio_file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Audio file is required."
        )

    contents = await audio_file.read()
    if not contents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Audio file is empty."
        )

    if len(contents) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Audio file exceeds maximum size ({MAX_AUDIO_BYTES // 1024 // 1024} MB).",
        )

    try:
        validate_audio_content_type(audio_file.content_type)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    t_start = time.time()
    t0_stt = time.time()
    try:
        stt_result = await stt_service.transcribe_bytes_async(
            contents, language=language
        )
    except Exception as exc:
        logger.error("Voice stream STT failure: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Transcription failed.",
        ) from exc

    t_stt_end = time.time()
    transcription = (stt_result.get("text") or "").strip()
    detected_lang = stt_result.get("language") or language or "auto"

    if not transcription:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No speech was detected in the supplied audio.",
        )

    conversation: Conversation | None = None
    if conversation_id:
        try:
            parsed_id = UUID(conversation_id)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid conversation_id.",
            ) from exc
        conversation = await _get_owned_conversation(
            session, current_user.id, parsed_id
        )
        if conversation is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found."
            )

    prefs = current_user.preferences or {}
    pref_provider = prefs.get("provider_preference")
    provider_override = (
        pref_provider if pref_provider and pref_provider != "auto" else None
    )
    memory_enabled = bool(prefs.get("memory_enabled", True))

    if conversation is None:
        title = (
            transcription[:40]
            if len(transcription) <= 40
            else transcription[:37] + "..."
        )
        conversation = Conversation(
            user_id=current_user.id,
            title=title,
            model_provider=provider_override or "auto",
        )
        session.add(conversation)
        await session.flush()
        await session.refresh(conversation)

    relevant_memories = []
    if memory_enabled:
        relevant_memories = await get_relevant_memories(
            session=session,
            user_id=current_user.id,
            query_text=transcription,
            limit=2,
            include_sensitive=False,
        )

    system_prompt = build_voice_system_prompt(
        user_name=current_user.display_name,
        top_memories=relevant_memories,
    )
    rag_sources: list[dict[str, str | int | float]] = []
    rag_requested = rag_enabled or document_id is not None
    if rag_requested:
        rag_chunks = await search_persisted_document_chunks(
            session,
            user_id=current_user.id,
            query=transcription,
            document_id=document_id,
            limit=2,
        )
        if rag_chunks:
            rag_context, rag_sources = build_rag_context(rag_chunks, max_chars=900)
            system_prompt += (
                rag_context
                + " Use relevant document evidence in the spoken answer. "
                "Do not claim facts unsupported by this context."
            )
        else:
            system_prompt += (
                " No relevant uploaded-document passages were found. Do not imply "
                "that an answer is supported by uploaded documents. If you answer "
                "from general knowledge, say that no relevant document source was found."
            )
    conv_id = conversation.id
    session.add(
        Message(
            conversation_id=conv_id,
            user_id=current_user.id,
            role="user",
            content=transcription,
            model_provider=None,
            device_id=device_id,
            idempotency_key=idempotency_key,
        )
    )
    await _commit_voice_user_message(session)

    async def sse_event_generator():
        yield (
            "data: "
            + json.dumps(
                {
                    "type": "transcription",
                    "text": transcription,
                    "language": detected_lang,
                    "conversation_id": str(conv_id),
                    "stt_ms": round((t_stt_end - t0_stt) * 1000, 1),
                    "rag_status": (
                        "sources_found"
                        if rag_sources
                        else ("no_relevant_sources" if rag_requested else "disabled")
                    ),
                }
            )
            + "\n\n"
        )
        if rag_sources:
            yield f"data: {json.dumps({'type': 'sources', 'sources': rag_sources})}\n\n"

        llm = get_llm_service()
        llm_ctx = LLMCallContext()
        sentence_buffer = ""
        all_tokens: list[str] = []
        sentence_idx = 0
        t0_llm = time.time()
        t_first_token: float | None = None
        cancelled = False

        event_queue: asyncio.Queue[dict | None] = asyncio.Queue()
        tts_queue: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue()

        async def _llm_producer() -> None:
            nonlocal sentence_buffer, sentence_idx, t_first_token
            try:
                async for token in llm.stream(
                    prompt=transcription,
                    system=system_prompt,
                    task_type=TaskType.VOICE.value,
                    provider_override=provider_override,
                    max_tokens=120,
                    context=llm_ctx,
                ):
                    if t_first_token is None:
                        t_first_token = time.time()
                    all_tokens.append(token)
                    sentence_buffer += token
                    await event_queue.put({"type": "token", "token": token})

                    match = re.search(r"([.!?\n])\s+", sentence_buffer)
                    if match:
                        split_pos = match.end()
                        sentence = sentence_buffer[:split_pos].strip()
                        sentence_buffer = sentence_buffer[split_pos:]
                        if sentence:
                            sentence_idx += 1
                            await tts_queue.put((sentence_idx, sentence))

                remaining = sentence_buffer.strip()
                if remaining:
                    sentence_idx += 1
                    await tts_queue.put((sentence_idx, remaining))
            except Exception as exc:
                await event_queue.put({"type": "error", "detail": str(exc)})
            finally:
                await tts_queue.put(None)

        async def _tts_worker() -> None:
            while True:
                item = await tts_queue.get()
                if item is None:
                    break
                idx, sentence_text = item
                audio_b64 = None
                audio_format = None
                if tts_service.is_configured():
                    try:
                        tts_res = await tts_service.generate_audio_with_format(
                            text=sentence_text, language=detected_lang
                        )
                        if tts_res.audio_bytes:
                            audio_b64 = base64.b64encode(tts_res.audio_bytes).decode("utf-8")
                            audio_format = tts_res.audio_format
                    except Exception as exc:
                        logger.warning("Streaming TTS sentence error: %s", type(exc).__name__)
                await event_queue.put(
                    {
                        "type": "audio",
                        "sentence_index": idx,
                        "sentence": sentence_text,
                        "audio_b64": audio_b64,
                        "audio_format": audio_format,
                    }
                )
            await event_queue.put(None)

        llm_task = asyncio.create_task(_llm_producer())
        tts_task = asyncio.create_task(_tts_worker())

        try:
            while True:
                ev = await event_queue.get()
                if ev is None:
                    break
                yield f"data: {json.dumps(ev)}\n\n"

            full_text = "".join(all_tokens)
            t_done = time.time()
            total_ms = round((t_done - t_start) * 1000, 1)
            llm_ms = round((t_done - t0_llm) * 1000, 1)
            ttft_ms = (
                round((t_first_token - t0_llm) * 1000, 1) if t_first_token else 0.0
            )
            yield (
                "data: "
                + json.dumps(
                    {
                        "type": "done",
                        "text": full_text,
                        "conversation_id": str(conv_id),
                        "provider": llm_ctx.provider_used or "unknown",
                        "model": llm_ctx.model_used or "unknown",
                        "total_ms": total_ms,
                        "llm_ms": llm_ms,
                        "ttft_ms": ttft_ms,
                        "sentences": sentence_idx,
                        "rag_chunks": len(rag_sources),
                        "rag_sources": rag_sources,
                        "rag_status": (
                            "sources_found"
                            if rag_sources
                            else ("no_relevant_sources" if rag_requested else "disabled")
                        ),
                        "citation_validation": check_rag_citations(full_text, rag_sources),
                    }
                )
                + "\n\n"
            )
        except asyncio.CancelledError:
            cancelled = True
            llm_task.cancel()
            tts_task.cancel()
        finally:
            await asyncio.gather(llm_task, tts_task, return_exceptions=True)
            full_text = "".join(all_tokens)
            if cancelled and full_text:
                full_text = f"{full_text} [interrupted]"
            if full_text:
                _track_bg_task(
                    _persist_voice_turn(
                        conversation_id=conv_id,
                        user_id=current_user.id,
                        response_text=full_text,
                        provider=llm_ctx.provider_used or provider_override or "ollama",
                        device_id=device_id,
                        idempotency_key=idempotency_key,
                    )
                )

    return StreamingResponse(
        sse_event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Conversation-Id": str(conv_id),
            "X-RAG-Chunks": str(len(rag_sources)),
            "X-RAG-Status": "sources_found" if rag_sources else ("no_relevant_sources" if rag_requested else "disabled"),
            "Access-Control-Expose-Headers": "X-Conversation-Id, X-RAG-Chunks, X-RAG-Status",
        },
    )
