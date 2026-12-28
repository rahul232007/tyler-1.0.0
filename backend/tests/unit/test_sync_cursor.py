"""Unit coverage for malformed and round-tripped synchronization cursors."""

import base64
import json
from datetime import datetime, timezone
from uuid import UUID

import pytest
from fastapi import HTTPException

from app.services.sync import (
    _CURSOR_KEYS,
    _EPOCH,
    _ZERO_UUID,
    _decode_cursor,
    _encode_cursor,
)


def test_sync_cursor_round_trip_preserves_all_positions():
    positions = {
        key: (datetime(2026, 12, 7, 10, 30, tzinfo=timezone.utc), UUID(int=index + 1))
        for index, key in enumerate(_CURSOR_KEYS)
    }

    assert _decode_cursor(_encode_cursor(positions)) == positions


@pytest.mark.parametrize(
    "cursor",
    [
        "not-base64!",
        base64.urlsafe_b64encode(b"[]").decode().rstrip("="),
        base64.urlsafe_b64encode(
            json.dumps({"messages": "bad-position"}).encode()
        ).decode().rstrip("="),
        base64.urlsafe_b64encode(
            json.dumps({"messages": ["not-a-date", "not-a-uuid"]}).encode()
        ).decode().rstrip("="),
        "A" * 4097,
    ],
)
def test_invalid_sync_cursor_returns_client_error(cursor: str):
    with pytest.raises(HTTPException) as exc_info:
        _decode_cursor(cursor)
    assert exc_info.value.status_code == 400


def test_empty_sync_cursor_starts_from_epoch():
    assert _decode_cursor(None) == {
        key: (_EPOCH, _ZERO_UUID) for key in _CURSOR_KEYS
    }
