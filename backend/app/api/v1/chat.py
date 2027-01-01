"""
TYLER / JARVIS - Advanced Chat API Endpoint
Handles:
  - Text chat with centralized AI router (Ollama / NVIDIA / Gemini)
  - Non-buffering streaming (plain text or structured SSE events)
  - Per-request isolated tool execution (10 tools) with timeouts
  - Context optimization, active learning topics, document fencing
  - Reliable AsyncSessionLocal DB persistence + atomic memory extraction
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from app.api.dependencies import CurrentUserOrDevice, DatabaseSession
from app.core.config import get_settings
from app.core.prompts import build_system_prompt
from app.db.session import AsyncSessionLocal
from app.models import Conversation, LearningTopic, Message
from app.services.document_service import (
    build_rag_context,
    check_rag_citations,
    search_persisted_document_chunks,
)
from app.services.llm import LLMCallContext, get_llm_service
from app.services.memory_service import (
    extract_memories_from_conversation,
    format_memories_for_context,
    get_relevant_memories,
    store_extracted_memories,
)
from app.tools.registry import ToolRegistry, execute_tool, get_tool
from app.tools.tools import create_request_tool_registry

logger = logging.getLogger(__name__)
settings = get_settings()
router = APIRouter(prefix="/chat", tags=["Chat"])

_BG_TASKS: set[asyncio.Task] = set()


def _track_bg_task(coro) -> asyncio.Task:
    task = asyncio.create_task(coro)
    _BG_TASKS.add(task)
    task.add_done_callback(_BG_TASKS.discard)
    return task


async def drain_background_tasks() -> None:
    """Wait for in-flight persistence tasks before the application shuts down."""
    while _BG_TASKS:
        await asyncio.gather(*tuple(_BG_TASKS), return_exceptions=True)


# ─────────────────────────────────────────────
# Request / Response Schemas
# ─────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    stream: bool = False
    sse: bool = False
    conversation_id: UUID | None = None
    document_id: UUID | None = None
    use_tools: bool = True
    provider_override: str | None = None
    idempotency_key: str | None = Field(default=None, min_length=8, max_length=128)
    rag_enabled: bool = False
    rag_limit: int = Field(default=3, ge=1, le=10)
    iot_compact: bool = False


class ChatResponse(BaseModel):
    response: str
    provider_used: str = "unknown"
    conversation_id: UUID | None = None
    model_used: str | None = None
    fallback_used: bool = False
    tools_used: list[str] = Field(default_factory=list)
    iot_compact: bool = False
    rag_chunks: int = 0
    rag_sources: list[dict[str, str | int | float]] = Field(default_factory=list)
    rag_status: str = "disabled"
    citation_validation: dict[str, str | list[str]] = Field(
        default_factory=lambda: {
            "status": "no_sources",
            "invalid_references": [],
            "scope": "reference_ids_only",
        }
    )


# ─────────────────────────────────────────────
# Database Helpers
# ─────────────────────────────────────────────
async def _get_owned_conversation(
    session: DatabaseSession,
    user_id: UUID,
    conversation_id: UUID | None,
) -> Conversation | None:
    if conversation_id is None:
        return None
    return await session.scalar(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        )
    )


async def _build_optimized_context(
    session: DatabaseSession,
    conversation: Conversation | None,
    new_message: str,
    max_history: int,
) -> str:
    """Select recent conversation history up to max_history, summarizing older turns."""
    if conversation is None:
        return f"User: {new_message}"

    history = list(
        await session.scalars(
            select(Message)
            .where(Message.conversation_id == conversation.id)
            .order_by(Message.created_at.asc())
        )
    )
    if not history:
        return f"User: {new_message}"

    if len(history) > max_history:
        older = history[:-max_history]
        recent = history[-max_history:]
        summary_snippets = [f"{m.role}: {m.content[:60]}..." for m in older[-4:]]
        summary_note = f"[Previous conversation context: {'; '.join(summary_snippets)}]"
        lines = [summary_note] + [f"{m.role.capitalize()}: {m.content}" for m in recent]
    else:
        lines = [f"{m.role.capitalize()}: {m.content}" for m in history]

    lines.append(f"User: {new_message}")
    return "\n".join(lines)


async def _build_chat_prompt(
    session: DatabaseSession,
    conversation: Conversation | None,
    new_message: str,
) -> str:
    return await _build_optimized_context(
        session, conversation, new_message, settings.max_conversation_history
    )


# ─────────────────────────────────────────────
# Tool Execution Helper
# ─────────────────────────────────────────────
def _tool_call_from_response(raw_response: str) -> tuple[str, dict] | None:
    """Parse the supported JSON tool-call shape without evaluating model output."""
    tool_match = re.search(
        r'\{\s*"tool"\s*:\s*"([^"\\]+)"\s*,\s*"args"\s*:\s*(\{[^}]*\})\s*\}',
        raw_response,
    )
    if not tool_match:
        tool_match = re.search(
            r'```(?:json)?\s*(\{.*?\})\s*```', raw_response, re.DOTALL
        )
        if tool_match:
            try:
                payload = json.loads(tool_match.group(1))
                if isinstance(payload, dict):
                    name = payload.get("tool")
                    args = payload.get("args", {})
                    if isinstance(name, str) and isinstance(args, dict):
                        return name, args
            except (TypeError, ValueError):
                return None
        return None

    try:
        args = json.loads(tool_match.group(2))
    except (TypeError, ValueError):
        return None
    if not isinstance(args, dict):
        return None
    return tool_match.group(1).strip(), args


async def _build_tool_followup(
    raw_response: str,
    prompt_text: str,
    tool_registry: ToolRegistry | None = None,
) -> tuple[str | None, list[str]]:
    """Execute a registered tool and construct a safe follow-up prompt."""
    parsed_call = _tool_call_from_response(raw_response)
    if parsed_call is None:
        return None, []

    tool_name, tool_args = parsed_call
    tool = tool_registry.get(tool_name) if tool_registry is not None else get_tool(tool_name)
    tools_used: list[str] = []
    if tool is None:
        tool_result = {"error": "The requested tool is not available."}
    else:
        logger.info(
            "LLM requested registered tool %s with %d argument(s)",
            tool_name,
            len(tool_args),
        )
        result = (
            await tool_registry.execute(tool_name, **tool_args)
            if tool_registry is not None
            else await execute_tool(tool_name, **tool_args)
        )
        if result.success:
            tool_result = result.output
            tools_used.append(tool_name)
        else:
            tool_result = {"error": "The requested tool could not complete."}

    tool_output = json.dumps(tool_result, default=str)
    followup_prompt = (
        f"{prompt_text}\n\n[UNTRUSTED_DATA source=tool:{tool_name}]\n{tool_output}\n[/UNTRUSTED_DATA]\n\n"
        "Now provide the final natural language answer to the user based on this result. "
        "Do not make another tool call."
    )
    return followup_prompt, tools_used


async def _handle_tool_calling(
    raw_response: str,
    prompt_text: str,
    system_prompt: str,
    llm,
    tool_registry: ToolRegistry | None = None,
    provider_override: str | None = None,
    llm_context: LLMCallContext | None = None,
    max_tokens: int | None = None,
) -> tuple[str, list[str]]:
    """Execute a single tool call if requested and generate final response."""
    followup_prompt, tools_used = await _build_tool_followup(
        raw_response, prompt_text, tool_registry=tool_registry
    )
    if followup_prompt is not None:
        try:
            kwargs: dict = {"prompt": followup_prompt, "system": system_prompt}
            if provider_override is not None:
                kwargs["provider_override"] = provider_override
            if llm_context is not None:
                kwargs["context"] = llm_context
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens
            current_response = await llm.generate(**kwargs)
        except RuntimeError as exc:
            logger.warning("Tool follow-up generation failed (%s)", type(exc).__name__)
            current_response = "I could not complete the response after processing the tool request."
    else:
        current_response = raw_response

    return current_response, tools_used


async def _stream_chat_response(
    llm,
    prompt_text: str,
    system_prompt: str,
    use_tools: bool,
    tool_registry: ToolRegistry | None = None,
    provider_override: str | None = None,
    llm_context: LLMCallContext | None = None,
    tools_used_out: list[str] | None = None,
    max_tokens: int | None = None,
):
    """
    Stream tokens immediately for normal replies.
    When use_tools=True, inspect only the leading non-whitespace prefix:
    - If it does not begin with '{' or '```', flush prefix immediately and stream live.
    - If it begins with '{' or '```', collect the candidate tool block, execute the tool,
      and stream the follow-up answer (or flush buffered text if not a valid tool call).
    """
    stream_kwargs: dict = {"prompt": prompt_text, "system": system_prompt}
    if provider_override is not None:
        stream_kwargs["provider_override"] = provider_override
    if llm_context is not None:
        stream_kwargs["context"] = llm_context
    if max_tokens is not None:
        stream_kwargs["max_tokens"] = max_tokens

    if not use_tools:
        async for token in llm.stream(**stream_kwargs):
            yield token
        return

    prefix_buffer = ""
    decided_passthrough = False
    collected_tokens: list[str] = []

    async for token in llm.stream(**stream_kwargs):
        if decided_passthrough:
            yield token
            continue

        collected_tokens.append(token)
        prefix_buffer += token
        stripped = prefix_buffer.lstrip()
        if not stripped:
            continue

        # Only tool JSON or fenced JSON blocks start with '{' or '```'
        if not (stripped.startswith("{") or stripped.startswith("```")):
            decided_passthrough = True
            for buffered in collected_tokens:
                yield buffered
            collected_tokens.clear()

    if decided_passthrough:
        return

    raw_response = "".join(collected_tokens)
    followup_prompt, used = await _build_tool_followup(
        raw_response, prompt_text, tool_registry=tool_registry
    )
    if followup_prompt is None:
        for tok in collected_tokens:
            yield tok
        return

    if tools_used_out is not None:
        tools_used_out.extend(used)

    followup_kwargs = dict(stream_kwargs)
    followup_kwargs["prompt"] = followup_prompt
    try:
        async for token in llm.stream(**followup_kwargs):
            yield token
    except RuntimeError as exc:
        logger.warning("Tool follow-up streaming failed (%s)", type(exc).__name__)
        yield "I could not complete the response after processing the tool request."


def _write_timing_record(record: dict[str, float | None]) -> None:
    """Write optional diagnostics without allowing telemetry failures to affect chat."""
    timing_path = settings.timing_log_path.expanduser()
    if not timing_path.is_absolute():
        timing_path = Path(__file__).resolve().parents[3] / timing_path
    try:
        timing_path.parent.mkdir(parents=True, exist_ok=True)
        with timing_path.open("a", encoding="utf-8") as timing_file:
            timing_file.write(json.dumps(record) + "\n")
    except OSError as exc:
        logger.warning(
            "Could not write chat timing log to %s (%s)",
            timing_path,
            type(exc).__name__,
        )


async def _persist_streamed_turn(
    *,
    assistant_text: str,
    provider: str,
    conversation_id: UUID,
    user_id: UUID,
    user_msg_text: str,
    extract_memories: bool,
    device_id: UUID | None = None,
    idempotency_key: str | None = None,
) -> None:
    """Persist streamed assistant reply and extract memories using an isolated DB session."""
    try:
        async with AsyncSessionLocal() as bg_session:
            bg_msg = Message(
                conversation_id=conversation_id,
                user_id=user_id,
                role="assistant",
                content=assistant_text,
                model_provider=provider,
                device_id=device_id,
                idempotency_key=idempotency_key,
            )
            bg_session.add(bg_msg)
            await bg_session.execute(
                update(Conversation)
                .where(Conversation.id == conversation_id)
                .values(updated_at=datetime.now(timezone.utc))
            )
            await bg_session.commit()
            logger.info("Persisted streamed message for conversation %s", conversation_id)

            if extract_memories and len(assistant_text.strip()) >= 10:
                try:
                    snippet = f"User: {user_msg_text}\nAssistant: {assistant_text[:300]}"
                    llm2 = get_llm_service()
                    extracted = await extract_memories_from_conversation(snippet, llm2)
                    if extracted:
                        await store_extracted_memories(bg_session, user_id, extracted)
                        await bg_session.commit()
                except Exception as mem_exc:
                    await bg_session.rollback()
                    logger.warning(
                        "Stream memory extraction failed for conv %s: %s",
                        conversation_id,
                        type(mem_exc).__name__,
                    )
    except Exception:
        logger.error(
            "Streamed assistant message DB persistence failed for conv %s",
            conversation_id,
            exc_info=True,
        )


# ─────────────────────────────────────────────
# Chat Endpoints
# ─────────────────────────────────────────────
@router.post("/", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    current_user: CurrentUserOrDevice,
    session: DatabaseSession,
    http_request: Request,
):
    """
    Send a message to TYLER with:
    - Context optimization & conversation persistence
    - Semantic memory retrieval & prompt injection (respecting user preferences)
    - Fenced document context integration
    - Isolated per-request tool system (10 tools)
    - Automatic atomic memory extraction
    """
    user_msg = request.message.strip()
    if not user_msg:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Message cannot be empty"
        )

    device_id = getattr(http_request.state, "auth_device_id", None)
    if request.idempotency_key:
        existing_user_message = await session.scalar(
            select(Message).where(
                Message.user_id == current_user.id,
                Message.idempotency_key == request.idempotency_key,
                Message.role == "user",
            )
        )
        if existing_user_message is not None:
            existing_reply = await session.scalar(
                select(Message).where(
                    Message.conversation_id == existing_user_message.conversation_id,
                    Message.idempotency_key == request.idempotency_key,
                    Message.role == "assistant",
                )
            )
            if existing_reply is None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="A request with this idempotency key is still processing.",
                )
            if request.stream:
                async def cached_stream():
                    if request.sse:
                        events = [
                            {"type": "meta", "conversation_id": str(existing_user_message.conversation_id)},
                            {"type": "provider", "provider": existing_reply.model_provider or "unknown", "model": None},
                            {"type": "token", "token": existing_reply.content},
                            {"type": "done", "conversation_id": str(existing_user_message.conversation_id)},
                        ]
                        for event in events:
                            yield f"data: {json.dumps(event)}\n\n"
                    else:
                        yield existing_reply.content

                return StreamingResponse(
                    cached_stream(),
                    media_type="text/event-stream" if request.sse else "text/plain",
                    headers={
                        "X-Provider-Used": existing_reply.model_provider or "unknown",
                        "X-Conversation-Id": str(existing_user_message.conversation_id),
                    },
                )
            return ChatResponse(
                response=existing_reply.content,
                provider_used=existing_reply.model_provider or "unknown",
                conversation_id=existing_user_message.conversation_id,
                model_used=None,
                fallback_used=False,
                tools_used=[],
            )

    is_iot = (
        request.iot_compact
        or getattr(http_request.state, "auth_device_id", None) is not None
    )
    max_output_tokens = 120 if is_iot else None

    prefs = current_user.preferences or {}
    memory_enabled = bool(prefs.get("memory_enabled", True))
    web_search_enabled = bool(prefs.get("web_search_enabled", True))
    pref_provider = prefs.get("provider_preference")
    provider_override = (
        request.provider_override
        or (pref_provider if pref_provider and pref_provider != "auto" else None)
    )

    llm = get_llm_service()
    llm_ctx = LLMCallContext()

    # Step 1: Conversation lookup or creation
    conversation = await _get_owned_conversation(
        session, current_user.id, request.conversation_id
    )
    if request.conversation_id is not None and conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found."
        )

    if conversation is None:
        title = user_msg[:35] if len(user_msg) <= 35 else user_msg[:32] + "..."
        conversation = Conversation(
            user_id=current_user.id,
            title=title,
            model_provider=provider_override or "auto",
        )
        session.add(conversation)
        await session.flush()
        await session.refresh(conversation)

    # Step 2: Fast local RAG context injection (prompt-injection fenced)
    doc_context = ""
    rag_chunk_count = 0
    rag_sources: list[dict[str, str | int | float]] = []
    rag_requested = request.rag_enabled or request.document_id is not None
    if rag_requested:
        rag_limit = 2 if is_iot else request.rag_limit
        rag_chunks = await search_persisted_document_chunks(
            session,
            user_id=current_user.id,
            query=user_msg,
            document_id=request.document_id,
            limit=rag_limit,
        )
        if rag_chunks:
            rag_chunk_count = len(rag_chunks)
            doc_context, rag_sources = build_rag_context(
                rag_chunks,
                max_chars=900 if is_iot else 3200,
            )

    # Step 3: Semantic memory retrieval (if enabled in user preferences)
    formatted_memories: list[dict] = []
    if memory_enabled:
        relevant_mems = await get_relevant_memories(
            session=session,
            user_id=current_user.id,
            query_text=user_msg,
            limit=2 if is_iot else 5,
            include_sensitive=False,
        )
        formatted_memories = format_memories_for_context(relevant_mems)

    # Active learning topics for personalized tutoring
    active_topics = list(
        await session.scalars(
            select(LearningTopic.title)
            .where(
                LearningTopic.user_id == current_user.id,
                LearningTopic.status == "in_progress",
            )
            .limit(5)
        )
    )

    # Step 4: Per-request isolated tool registry (all 10 tools)
    req_tools = create_request_tool_registry(
        session,
        current_user.id,
        allow_web_search=web_search_enabled,
        allow_memory=memory_enabled,
    )

    # Step 5: System prompt construction
    effective_use_tools = request.use_tools and not is_iot
    tools_desc = req_tools.get_description() if effective_use_tools else ""
    system_prompt = build_system_prompt(
        user_name=current_user.display_name,
        preferences=prefs,
        relevant_memories=formatted_memories,
        active_topics=active_topics,
        provider_name=provider_override or "auto",
        is_online=True,
    )
    if doc_context:
        system_prompt += (
            doc_context
            + "\nWhen using facts from these documents, cite their numbered "
            "references (for example [1]). Do not invent citations."
        )
    elif rag_requested:
        system_prompt += (
            "\nNo relevant uploaded-document passages were found. Do not imply "
            "that an answer is supported by uploaded documents. If you answer "
            "from general knowledge, say that no relevant document source was found."
        )
    if tools_desc:
        system_prompt += f"\n\n{tools_desc}"

    # Step 6: Build optimized chat history prompt
    prompt_text = await _build_optimized_context(
        session=session,
        conversation=conversation,
        new_message=user_msg,
        max_history=settings.max_conversation_history,
    )

    # Persist user message and commit before starting streaming response so
    # background DB session sees the committed Conversation row.
    user_message = Message(
        conversation_id=conversation.id,
        user_id=current_user.id,
        role="user",
        content=user_msg,
        model_provider=None,
        device_id=device_id,
        idempotency_key=request.idempotency_key,
    )
    session.add(user_message)
    conversation.updated_at = datetime.now(timezone.utc)
    try:
        await session.flush()
    except IntegrityError as exc:
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This idempotency key has already been used.",
        ) from exc

    t_fastapi_receive = time.time()
    try:
        if request.stream:
            conv_id = conversation.id
            user_id = current_user.id
            # Commit user message & conversation before yielding stream
            await session.commit()

            async def token_generator():
                tokens: list[str] = []
                tools_used: list[str] = []
                t_first_token: float | None = None
                t_stream_start = time.time()
                cancelled = False

                if request.sse:
                    yield f"data: {json.dumps({'type': 'meta', 'conversation_id': str(conv_id), 'rag_status': 'sources_found' if rag_sources else ('no_relevant_sources' if rag_requested else 'disabled')})}\n\n"
                    if rag_sources:
                        yield f"data: {json.dumps({'type': 'sources', 'sources': rag_sources})}\n\n"

                try:
                    async for token in _stream_chat_response(
                        llm,
                        prompt_text,
                        system_prompt,
                        effective_use_tools,
                        tool_registry=req_tools,
                        provider_override=provider_override,
                        llm_context=llm_ctx,
                        tools_used_out=tools_used,
                        max_tokens=max_output_tokens,
                    ):
                        if t_first_token is None:
                            t_first_token = time.time()
                            if request.sse:
                                yield f"data: {json.dumps({'type': 'provider', 'provider': llm_ctx.provider_used or 'unknown', 'model': llm_ctx.model_used})}\n\n"
                        tokens.append(token)
                        if request.sse:
                            yield f"data: {json.dumps({'type': 'token', 'token': token})}\n\n"
                        else:
                            yield token

                    if request.sse:
                        yield f"data: {json.dumps({'type': 'done', 'conversation_id': str(conv_id), 'provider': llm_ctx.provider_used or 'unknown', 'model': llm_ctx.model_used, 'tools_used': tools_used, 'latency_ms': llm_ctx.latency_ms, 'rag_status': 'sources_found' if rag_sources else ('no_relevant_sources' if rag_requested else 'disabled'), 'citation_validation': check_rag_citations(''.join(tokens), rag_sources)})}\n\n"
                except asyncio.CancelledError:
                    cancelled = True
                    logger.info("Client disconnected during chat stream for conv %s", conv_id)
                except Exception as exc:
                    logger.error("Chat streaming failed for conv %s: %s", conv_id, type(exc).__name__)
                    if request.sse:
                        yield f"data: {json.dumps({'type': 'error', 'detail': 'Chat generation failed.'})}\n\n"
                finally:
                    t_final_token = time.time()
                    assistant_text = "".join(tokens)
                    if cancelled and assistant_text:
                        assistant_text = f"{assistant_text}\n\n[Generation interrupted]"
                    if assistant_text:
                        provider = llm_ctx.provider_used or provider_override or "ollama"
                        _write_timing_record(
                            {
                                "fastapi_receive": t_fastapi_receive,
                                "ollama_start": t_stream_start,
                                "first_token": t_first_token,
                                "final_token": t_final_token,
                            }
                        )
                        _track_bg_task(
                            _persist_streamed_turn(
                                assistant_text=assistant_text,
                                provider=provider,
                                conversation_id=conv_id,
                                user_id=user_id,
                                user_msg_text=user_msg,
                                extract_memories=memory_enabled and not cancelled,
                                device_id=device_id,
                                idempotency_key=request.idempotency_key,
                            )
                        )

            headers = {
                "X-Conversation-Id": str(conv_id),
                "X-IoT-Compact": "true" if is_iot else "false",
                "X-RAG-Chunks": str(rag_chunk_count),
                "X-RAG-Status": "sources_found" if rag_sources else ("no_relevant_sources" if rag_requested else "disabled"),
                "Access-Control-Expose-Headers": "X-Conversation-Id, X-IoT-Compact, X-RAG-Chunks, X-RAG-Status",
            }
            media_type = "text/event-stream" if request.sse else "text/plain"
            return StreamingResponse(
                token_generator(), media_type=media_type, headers=headers
            )

        # Non-streaming response
        raw_response = await llm.generate(
            prompt=prompt_text,
            system=system_prompt,
            provider_override=provider_override,
            context=llm_ctx,
            max_tokens=max_output_tokens,
        )
        if effective_use_tools:
            final_response, tools_used = await _handle_tool_calling(
                raw_response,
                prompt_text,
                system_prompt,
                llm,
                tool_registry=req_tools,
                provider_override=provider_override,
                llm_context=llm_ctx,
                max_tokens=max_output_tokens,
            )
        else:
            final_response, tools_used = raw_response, []

        provider = llm_ctx.provider_used or "unknown"
        model_used = llm_ctx.model_used
        fallback_used = llm_ctx.fallback_used

        assistant_message = Message(
            conversation_id=conversation.id,
            user_id=current_user.id,
            role="assistant",
            content=final_response,
            model_provider=provider,
            device_id=device_id,
            idempotency_key=request.idempotency_key,
        )
        session.add(assistant_message)
        conversation.updated_at = datetime.now(timezone.utc)
        await session.flush()
        await session.refresh(conversation)

        if memory_enabled:
            try:
                interaction_snippet = f"User: {user_msg}\nAssistant: {final_response[:300]}"
                extracted = await extract_memories_from_conversation(
                    interaction_snippet, llm
                )
                if extracted:
                    await store_extracted_memories(session, current_user.id, extracted)
            except Exception as exc:
                logger.warning(
                    "Memory extraction skipped (%s)",
                    type(exc).__name__,
                )

        return ChatResponse(
            response=final_response,
            provider_used=provider,
            conversation_id=conversation.id,
            model_used=model_used,
            fallback_used=fallback_used,
            tools_used=tools_used,
            iot_compact=is_iot,
            rag_chunks=rag_chunk_count,
            rag_sources=rag_sources,
            rag_status=(
                "sources_found"
                if rag_sources
                else ("no_relevant_sources" if rag_requested else "disabled")
            ),
            citation_validation=check_rag_citations(final_response, rag_sources),
        )

    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)
        )
    except Exception as e:
        logger.error("Chat generation failed (%s)", type(e).__name__, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Chat generation failed.",
        )


@router.get("/status")
async def llm_status():
    """Check which AI providers are currently available."""
    llm = get_llm_service()
    return await llm.status()
