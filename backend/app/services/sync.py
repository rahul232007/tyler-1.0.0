"""Cursor-based synchronization helpers for conversations, memories, and devices."""

import base64
import binascii
import json
from datetime import datetime, timezone
from uuid import UUID

from fastapi import HTTPException, status
from sqlalchemy import select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Conversation, Device, Message, PersonalMemory, SyncEvent, User

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_ZERO_UUID = UUID(int=0)
_CURSOR_KEYS = ("messages", "conversations", "memories", "devices", "events", "user")


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _decode_cursor(cursor: str | None) -> dict[str, tuple[datetime, UUID]]:
    values = {key: (_EPOCH, _ZERO_UUID) for key in _CURSOR_KEYS}
    if not cursor:
        return values
    try:
        if len(cursor) > 4096:
            raise ValueError("cursor exceeds maximum size")
        raw = base64.b64decode(
            cursor + "=" * (-len(cursor) % 4), altchars=b"-_", validate=True
        )
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("cursor payload must be an object")
        for key in _CURSOR_KEYS:
            pair = payload.get(key)
            if pair is None:
                continue
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("cursor position is malformed")
            timestamp = datetime.fromisoformat(pair[0].replace("Z", "+00:00"))
            values[key] = (_utc(timestamp), UUID(pair[1]))
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        binascii.Error,
        UnicodeDecodeError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid synchronization cursor.",
        ) from exc
    return values


def _encode_cursor(values: dict[str, tuple[datetime, UUID]]) -> str:
    payload = {
        key: [_utc(timestamp).isoformat(), str(identifier)]
        for key, (timestamp, identifier) in values.items()
    }
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(encoded).decode("ascii").rstrip("=")


def record_sync_event(
    session: AsyncSession,
    user_id: UUID,
    entity_type: str,
    entity_id: UUID | None,
    action: str,
) -> None:
    session.add(
        SyncEvent(
            user_id=user_id,
            entity_type=entity_type,
            entity_id=entity_id,
            action=action,
        )
    )


async def collect_sync_changes(
    session: AsyncSession,
    user: User,
    *,
    cursor: str | None,
    limit: int,
) -> dict[str, object]:
    """Return one bounded delta page and an opaque keyset cursor for the next page."""
    positions = _decode_cursor(cursor)
    next_positions = dict(positions)

    messages = list(
        await session.scalars(
            select(Message)
            .join(Conversation, Message.conversation_id == Conversation.id)
            .where(
                Conversation.user_id == user.id,
                tuple_(Message.created_at, Message.id)
                > positions["messages"],
            )
            .order_by(Message.created_at, Message.id)
            .limit(limit)
        )
    )
    conversations = list(
        await session.scalars(
            select(Conversation)
            .where(
                Conversation.user_id == user.id,
                tuple_(Conversation.updated_at, Conversation.id)
                > positions["conversations"],
            )
            .order_by(Conversation.updated_at, Conversation.id)
            .limit(limit)
        )
    )
    memories = list(
        await session.scalars(
            select(PersonalMemory)
            .where(
                PersonalMemory.user_id == user.id,
                tuple_(PersonalMemory.updated_at, PersonalMemory.id)
                > positions["memories"],
            )
            .order_by(PersonalMemory.updated_at, PersonalMemory.id)
            .limit(limit)
        )
    )
    devices = list(
        await session.scalars(
            select(Device)
            .where(
                Device.user_id == user.id,
                tuple_(Device.updated_at, Device.id) > positions["devices"],
            )
            .order_by(Device.updated_at, Device.id)
            .limit(limit)
        )
    )
    events = list(
        await session.scalars(
            select(SyncEvent)
            .where(
                SyncEvent.user_id == user.id,
                tuple_(SyncEvent.created_at, SyncEvent.id) > positions["events"],
            )
            .order_by(SyncEvent.created_at, SyncEvent.id)
            .limit(limit)
        )
    )

    for key, rows, timestamp_field in (
        ("messages", messages, "created_at"),
        ("conversations", conversations, "updated_at"),
        ("memories", memories, "updated_at"),
        ("devices", devices, "updated_at"),
        ("events", events, "created_at"),
    ):
        if rows:
            last_row = rows[-1]
            next_positions[key] = (
                _utc(getattr(last_row, timestamp_field)),
                last_row.id,
            )

    user_position = (_utc(user.updated_at), user.id)
    preferences_changed = user_position > positions["user"]
    if preferences_changed:
        next_positions["user"] = user_position

    has_more = any(
        len(rows) == limit
        for rows in (messages, conversations, memories, devices, events)
    )
    has_changes = preferences_changed or any(
        (messages, conversations, memories, devices, events)
    )

    return {
        "messages": [
            {
                "id": str(row.id),
                "conversation_id": str(row.conversation_id),
                "role": row.role,
                "content": row.content,
                "model_provider": row.model_provider,
                "device_id": str(row.device_id) if row.device_id else None,
                "idempotency_key": row.idempotency_key,
                "created_at": _utc(row.created_at).isoformat(),
            }
            for row in messages
        ],
        "conversations": [
            {
                "id": str(row.id),
                "title": row.title,
                "model_provider": row.model_provider,
                "updated_at": _utc(row.updated_at).isoformat(),
            }
            for row in conversations
        ],
        "memories": [
            {
                "id": str(row.id),
                "category": row.category,
                "memory_key": row.memory_key,
                "value": {"redacted": True} if row.is_sensitive else row.value,
                "is_sensitive": row.is_sensitive,
                "importance": row.importance,
                "updated_at": _utc(row.updated_at).isoformat(),
            }
            for row in memories
        ],
        "devices": [
            {
                "id": str(row.id),
                "name": row.name,
                "device_type": row.device_type,
                "firmware_version": row.firmware_version,
                "status": row.status,
                "last_seen_at": _utc(row.last_seen_at).isoformat()
                if row.last_seen_at
                else None,
                "updated_at": _utc(row.updated_at).isoformat(),
            }
            for row in devices
        ],
        "events": [
            {
                "id": str(row.id),
                "entity_type": row.entity_type,
                "entity_id": str(row.entity_id) if row.entity_id else None,
                "action": row.action,
                "created_at": _utc(row.created_at).isoformat(),
            }
            for row in events
        ],
        "preferences": user.preferences if preferences_changed else None,
        "next_cursor": _encode_cursor(next_positions),
        "has_more": has_more,
        "has_changes": has_changes,
    }
