"""TYLER / JARVIS Tools — Stateless and per-request session-bound tools."""

from __future__ import annotations

import ast
import json
import logging
import math
import operator
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from app.tools.base import BaseTool, ToolResult
from app.tools.registry import ToolRegistry, _registry, register_tool

logger = logging.getLogger(__name__)


def _escape_ilike(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


# ─────────────────────────────────────────────
# Web Search Tool
# ─────────────────────────────────────────────
class WebSearchTool(BaseTool):
    name = "web_search"
    description = "Search the web for current information. Args: query (str), max_results (int, optional)."

    async def execute(
        self, query: str = "", max_results: int = 5, **_: Any
    ) -> ToolResult:
        if not query.strip():
            return self._err("Query cannot be empty.")
        from app.services.search_service import (
            format_search_results_for_context,
            web_search,
        )

        safe_limit = max(1, min(int(max_results or 5), 10))
        results = await web_search(query, max_results=safe_limit)
        if not results:
            return self._ok({"results": [], "formatted": "No results found."})
        formatted = format_search_results_for_context(results)
        return self._ok(
            {
                "results": [r.to_dict() for r in results],
                "formatted": formatted,
            }
        )


# ─────────────────────────────────────────────
# Memory Tools (Search, Create, Update, Delete)
# ─────────────────────────────────────────────
class MemorySearchTool(BaseTool):
    name = "memory_search"
    description = (
        "Search the user's personal memories. Args: query (str), limit (int, optional)."
    )

    def __init__(self, session=None, user_id=None):
        self._session = session
        self._user_id = user_id

    async def execute(self, query: str = "", limit: int = 5, **_: Any) -> ToolResult:
        if not self._session or not self._user_id:
            return self._err("Memory search requires an authenticated session.")
        if not query.strip():
            return self._err("Query cannot be empty.")
        from app.services.memory_service import (
            format_memories_for_context,
            get_relevant_memories,
        )

        safe_limit = max(1, min(int(limit or 5), 20))
        memories = await get_relevant_memories(
            self._session, self._user_id, query, limit=safe_limit, include_sensitive=False
        )
        formatted = format_memories_for_context(memories, reveal_sensitive=False)
        return self._ok({"memories": formatted, "count": len(formatted)})


class MemoryCreateTool(BaseTool):
    name = "memory_create"
    description = (
        "Create a personal memory for the user. "
        "Args: category (preference|learning|goal|project|context|other), memory_key (str), value (dict), is_sensitive (bool, optional)."
    )

    def __init__(self, session=None, user_id=None):
        self._session = session
        self._user_id = user_id

    async def execute(
        self,
        category: str = "context",
        memory_key: str = "",
        value: dict[str, Any] | str | None = None,
        is_sensitive: bool = False,
        **_: Any,
    ) -> ToolResult:
        if not self._session or not self._user_id:
            return self._err("Memory creation requires an authenticated session.")
        from pydantic import ValidationError
        from sqlalchemy import select

        from app.models import PersonalMemory
        from app.schemas.memory import MemoryCreate
        from app.services.memory_service import compute_embedding, encode_memory_value

        normalized_val = {"note": value} if isinstance(value, str) else value
        try:
            validated = MemoryCreate(
                category=category,  # type: ignore[arg-type]
                memory_key=memory_key,
                value=normalized_val or {},
                is_sensitive=bool(is_sensitive),
                source="assistant_tool",
            )
        except ValidationError as exc:
            return self._err(f"Invalid memory payload: {exc.errors()[0].get('msg', 'invalid')}")

        stored_val, encrypted_val = encode_memory_value(
            validated.value, validated.is_sensitive
        )
        embedding = None
        if not validated.is_sensitive:
            mem_text = f"{validated.memory_key} {json.dumps(validated.value)}"
            embedding = {"vector": compute_embedding(mem_text), "model": "tfidf"}

        bind = self._session.get_bind()
        dialect_name = bind.dialect.name if bind is not None else "postgresql"
        if dialect_name == "postgresql":
            import uuid

            from sqlalchemy.dialects.postgresql import insert as pg_insert

            stmt = pg_insert(PersonalMemory).values(
                id=uuid.uuid4(),
                user_id=self._user_id,
                category=validated.category,
                memory_key=validated.memory_key,
                value=stored_val,
                is_sensitive=validated.is_sensitive,
                source=validated.source,
                importance=0.6,
                encrypted_value=encrypted_val,
                embedding=embedding,
            ).on_conflict_do_nothing(constraint="uq_personal_memories_key")
            result = await self._session.execute(stmt)
            await self._session.flush()
            if not result.rowcount:
                return self._err(
                    "A memory with this category and key already exists."
                )
            created_id = await self._session.scalar(
                select(PersonalMemory.id).where(
                    PersonalMemory.user_id == self._user_id,
                    PersonalMemory.category == validated.category,
                    PersonalMemory.memory_key == validated.memory_key,
                )
            )
        else:
            existing = await self._session.scalar(
                select(PersonalMemory.id).where(
                    PersonalMemory.user_id == self._user_id,
                    PersonalMemory.category == validated.category,
                    PersonalMemory.memory_key == validated.memory_key,
                )
            )
            if existing is not None:
                return self._err(
                    "A memory with this category and key already exists."
                )
            mem = PersonalMemory(
                user_id=self._user_id,
                category=validated.category,
                memory_key=validated.memory_key,
                value=stored_val,
                is_sensitive=validated.is_sensitive,
                source=validated.source,
                importance=0.6,
                encrypted_value=encrypted_val,
                embedding=embedding,
            )
            self._session.add(mem)
            await self._session.flush()
            created_id = mem.id

        return self._ok(
            {
                "id": str(created_id),
                "category": validated.category,
                "memory_key": validated.memory_key,
                "created": True,
            }
        )


class MemoryUpdateTool(BaseTool):
    name = "memory_update"
    description = (
        "Update an existing personal memory by category and memory_key. "
        "Args: category (str), memory_key (str), value (dict), is_sensitive (bool, optional)."
    )

    def __init__(self, session=None, user_id=None):
        self._session = session
        self._user_id = user_id

    async def execute(
        self,
        category: str = "",
        memory_key: str = "",
        value: dict[str, Any] | str | None = None,
        is_sensitive: bool | None = None,
        **_: Any,
    ) -> ToolResult:
        if not self._session or not self._user_id:
            return self._err("Memory update requires an authenticated session.")
        from pydantic import ValidationError
        from sqlalchemy import select

        from app.models import PersonalMemory
        from app.schemas.memory import MemoryUpdate
        from app.services.memory_service import compute_embedding, encode_memory_value

        mem = await self._session.scalar(
            select(PersonalMemory).where(
                PersonalMemory.user_id == self._user_id,
                PersonalMemory.category == category.strip().lower(),
                PersonalMemory.memory_key == memory_key.strip().lower(),
            )
        )
        if mem is None:
            return self._err("Memory not found.")

        normalized_val = {"note": value} if isinstance(value, str) else value
        try:
            validated = MemoryUpdate(value=normalized_val, is_sensitive=is_sensitive)
        except ValidationError as exc:
            return self._err(f"Invalid update payload: {exc}")

        new_is_sensitive = (
            validated.is_sensitive
            if validated.is_sensitive is not None
            else mem.is_sensitive
        )
        if validated.value is not None:
            stored_val, encrypted_val = encode_memory_value(
                validated.value, new_is_sensitive
            )
            mem.value = stored_val
            mem.encrypted_value = encrypted_val
            mem.is_sensitive = new_is_sensitive
            mem.embedding = (
                None
                if new_is_sensitive
                else {
                    "vector": compute_embedding(
                        f"{mem.memory_key} {json.dumps(validated.value)}"
                    ),
                    "model": "tfidf",
                }
            )
        await self._session.flush()
        return self._ok(
            {"id": str(mem.id), "memory_key": mem.memory_key, "updated": True}
        )


class MemoryDeleteTool(BaseTool):
    name = "memory_delete"
    description = (
        "Delete a personal memory owned by the user. Args: category (str), memory_key (str)."
    )

    def __init__(self, session=None, user_id=None):
        self._session = session
        self._user_id = user_id

    async def execute(
        self, category: str = "", memory_key: str = "", **_: Any
    ) -> ToolResult:
        if not self._session or not self._user_id:
            return self._err("Memory deletion requires an authenticated session.")
        if not category.strip() or not memory_key.strip():
            return self._err("category and memory_key are required.")
        from sqlalchemy import select

        from app.models import PersonalMemory

        mem = await self._session.scalar(
            select(PersonalMemory).where(
                PersonalMemory.user_id == self._user_id,
                PersonalMemory.category == category.strip().lower(),
                PersonalMemory.memory_key == memory_key.strip().lower(),
            )
        )
        if mem is None:
            return self._err("Memory not found.")
        await self._session.delete(mem)
        await self._session.flush()
        return self._ok({"deleted": True, "memory_key": mem.memory_key})


# ─────────────────────────────────────────────
# DateTime Tool
# ─────────────────────────────────────────────
class DateTimeTool(BaseTool):
    name = "datetime_tool"
    description = "Get current date and time. No args required."
    requires_auth = False

    async def execute(self, **_: Any) -> ToolResult:
        now = datetime.now(UTC)
        return self._ok(
            {
                "utc": now.isoformat(),
                "date": now.strftime("%Y-%m-%d"),
                "time": now.strftime("%H:%M:%S"),
                "day_of_week": now.strftime("%A"),
                "timezone": "UTC",
            }
        )


# ─────────────────────────────────────────────
# Calculator Tool (safe AST evaluator)
# ─────────────────────────────────────────────
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}

_SAFE_NAMES = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "pi": math.pi,
    "e": math.e,
    "pow": math.pow,
    "int": int,
    "float": float,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_NAMES:
        return _SAFE_NAMES[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.Call):
        func_name = node.func.id if isinstance(node.func, ast.Name) else ""
        if func_name in _SAFE_NAMES and callable(_SAFE_NAMES[func_name]):
            args = [_safe_eval(a) for a in node.args]
            return _SAFE_NAMES[func_name](*args)
    raise ValueError(f"Unsafe expression element: {type(node).__name__}")


class CalculatorTool(BaseTool):
    name = "calculator"
    description = "Evaluate a math expression safely. Args: expression (str). E.g. '2+2', 'sqrt(144)', 'sin(pi/2)'."
    requires_auth = False

    async def execute(self, expression: str = "", **_: Any) -> ToolResult:
        if not expression.strip():
            return self._err("Expression cannot be empty.")
        try:
            tree = ast.parse(expression.strip(), mode="eval")
            result = _safe_eval(tree)
            return self._ok({"expression": expression, "result": result})
        except ZeroDivisionError:
            return self._err("Division by zero.")
        except (ValueError, TypeError) as exc:
            return self._err(f"Invalid expression: {exc}")
        except SyntaxError as exc:
            return self._err(f"Syntax error: {exc}")


# ─────────────────────────────────────────────
# Conversation Search & History Tools
# ─────────────────────────────────────────────
class ConversationSearchTool(BaseTool):
    name = "conversation_search"
    description = "Search past conversations. Args: query (str), limit (int, optional)."

    def __init__(self, session=None, user_id=None):
        self._session = session
        self._user_id = user_id

    async def execute(self, query: str = "", limit: int = 5, **_: Any) -> ToolResult:
        if not self._session or not self._user_id:
            return self._err("Conversation search requires an authenticated session.")
        if not query.strip():
            return self._err("Query cannot be empty.")
        from sqlalchemy import select

        from app.models import Conversation, Message

        safe_limit = max(1, min(int(limit or 5), 20))
        escaped = _escape_ilike(query.strip())
        stmt = (
            select(Message.content, Conversation.id, Conversation.title, Message.created_at)
            .join(Conversation, Message.conversation_id == Conversation.id)
            .where(
                Conversation.user_id == self._user_id,
                Message.content.ilike(f"%{escaped}%", escape="\\"),
            )
            .order_by(Message.created_at.desc())
            .limit(safe_limit)
        )
        rows = (await self._session.execute(stmt)).all()
        results = [
            {
                "conversation_id": str(r.id),
                "title": r.title,
                "snippet": r.content[:200],
                "date": str(r.created_at),
            }
            for r in rows
        ]
        return self._ok({"results": results, "count": len(results)})


class ConversationHistoryTool(BaseTool):
    name = "conversation_history"
    description = (
        "Fetch recent conversations or messages for a specific conversation_id. "
        "Args: conversation_id (str, optional), limit (int, optional)."
    )

    def __init__(self, session=None, user_id=None):
        self._session = session
        self._user_id = user_id

    async def execute(
        self, conversation_id: str | None = None, limit: int = 10, **_: Any
    ) -> ToolResult:
        if not self._session or not self._user_id:
            return self._err("Conversation history requires an authenticated session.")
        from sqlalchemy import select

        from app.models import Conversation, Message

        safe_limit = max(1, min(int(limit or 10), 30))
        if conversation_id:
            try:
                conv_uuid = UUID(str(conversation_id))
            except ValueError:
                return self._err("Invalid conversation_id.")
            conv = await self._session.scalar(
                select(Conversation).where(
                    Conversation.id == conv_uuid,
                    Conversation.user_id == self._user_id,
                )
            )
            if conv is None:
                return self._err("Conversation not found.")
            msgs = list(
                await self._session.scalars(
                    select(Message)
                    .where(Message.conversation_id == conv.id)
                    .order_by(Message.created_at.desc())
                    .limit(safe_limit)
                )
            )
            msgs.reverse()
            return self._ok(
                {
                    "conversation_id": str(conv.id),
                    "title": conv.title,
                    "messages": [
                        {"role": m.role, "content": m.content[:400]} for m in msgs
                    ],
                }
            )

        convs = list(
            await self._session.scalars(
                select(Conversation)
                .where(Conversation.user_id == self._user_id)
                .order_by(Conversation.updated_at.desc())
                .limit(safe_limit)
            )
        )
        return self._ok(
            {
                "conversations": [
                    {
                        "id": str(c.id),
                        "title": c.title,
                        "updated_at": str(c.updated_at),
                    }
                    for c in convs
                ]
            }
        )


# ─────────────────────────────────────────────
# Document Search Tool
# ─────────────────────────────────────────────
class DocumentSearchTool(BaseTool):
    name = "document_search"
    description = "Search uploaded documents. Args: query (str)."

    def __init__(self, session=None, user_id=None):
        self._session = session
        self._user_id = user_id

    async def execute(self, query: str = "", **_: Any) -> ToolResult:
        if not self._session or not self._user_id:
            return self._err("Document search requires an authenticated session.")
        if not query.strip():
            return self._err("Query cannot be empty.")
        from sqlalchemy import select

        from app.models import Document

        escaped = _escape_ilike(query.strip())
        stmt = (
            select(Document)
            .where(
                Document.user_id == self._user_id,
                Document.extracted_text.ilike(f"%{escaped}%", escape="\\"),
            )
            .limit(3)
        )
        docs = list(await self._session.scalars(stmt))
        results = [
            {
                "document_id": str(d.id),
                "filename": d.filename,
                "snippet": (d.extracted_text or "")[:300],
            }
            for d in docs
        ]
        return self._ok({"results": results, "count": len(results)})


# ─────────────────────────────────────────────
# Learning Assistant Tool (and legacy alias)
# ─────────────────────────────────────────────
class LearningAssistantTool(BaseTool):
    name = "learning_assistant"
    description = (
        "Get the user's current learning topics, progress, and weak topics. No args required."
    )

    def __init__(self, session=None, user_id=None):
        self._session = session
        self._user_id = user_id

    async def execute(self, **_: Any) -> ToolResult:
        if not self._session or not self._user_id:
            return self._err("Learning assistant requires an authenticated session.")
        from sqlalchemy import select

        from app.models import LearningProgress, LearningTopic
        from app.services.learning import detect_weak_topics

        topics = list(
            await self._session.scalars(
                select(LearningTopic)
                .where(LearningTopic.user_id == self._user_id)
                .limit(10)
            )
        )
        progress_rows = list(
            await self._session.scalars(
                select(LearningProgress).where(
                    LearningProgress.user_id == self._user_id
                )
            )
        )
        progress_by_topic = {p.topic_id: p for p in progress_rows}
        weak = await detect_weak_topics(self._session, self._user_id)
        result = [
            {
                "title": t.title,
                "status": t.status,
                "difficulty": t.difficulty_level,
                "percent_complete": (
                    progress_by_topic[t.id].percent_complete
                    if t.id in progress_by_topic
                    else 0.0
                ),
            }
            for t in topics
        ]
        return self._ok(
            {
                "topics": result,
                "count": len(result),
                "weak_topics": [w.model_dump(mode="json") for w in weak],
            }
        )


class LearningTool(LearningAssistantTool):
    name = "learning_tool"


# ─────────────────────────────────────────────
# Registration & Per-Request Registry Factory
# ─────────────────────────────────────────────
def register_stateless_tools() -> None:
    """Register tools that don't need DB session (stateless tools)."""
    register_tool(WebSearchTool())
    register_tool(DateTimeTool())
    register_tool(CalculatorTool())


def get_session_tools(session, user_id) -> list[BaseTool]:
    """Return session-bound tool instances (need DB access)."""
    return [
        MemorySearchTool(session=session, user_id=user_id),
        MemoryCreateTool(session=session, user_id=user_id),
        MemoryUpdateTool(session=session, user_id=user_id),
        MemoryDeleteTool(session=session, user_id=user_id),
        ConversationSearchTool(session=session, user_id=user_id),
        ConversationHistoryTool(session=session, user_id=user_id),
        DocumentSearchTool(session=session, user_id=user_id),
        LearningAssistantTool(session=session, user_id=user_id),
    ]


def create_request_tool_registry(
    session,
    user_id,
    *,
    allow_web_search: bool = True,
    allow_memory: bool = True,
) -> ToolRegistry:
    """Build an isolated ToolRegistry containing stateless + session-bound tools."""
    registry = ToolRegistry(_registry)
    if not allow_web_search:
        registry.remove("web_search")
    for tool in get_session_tools(session, user_id):
        if not allow_memory and tool.name.startswith("memory_"):
            continue
        registry.register(tool)
    return registry
