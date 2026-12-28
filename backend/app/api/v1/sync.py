"""Authenticated delta synchronization over HTTP and WebSocket."""

import asyncio
import json
import logging

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import select

from app.api.dependencies import CurrentUserOrDevice, DatabaseSession, get_current_user
from app.core.security import hash_opaque_token
from app.db.session import AsyncSessionLocal
from app.models import Device, User
from app.services.sync import collect_sync_changes

router = APIRouter(tags=["Synchronization"])
logger = logging.getLogger(__name__)
SYNC_WS_POLL_SECONDS = 3.0


@router.get("/sync")
async def read_sync_delta(
    current_user: CurrentUserOrDevice,
    session: DatabaseSession,
    cursor: str | None = None,
    limit: int = Query(default=200, ge=1, le=500),
) -> dict[str, object]:
    """Fetch a bounded delta page; persist the returned cursor for the next request."""
    return await collect_sync_changes(session, current_user, cursor=cursor, limit=limit)


async def _resolve_websocket_user(token: str, session) -> User:
    if token.startswith("tyler_device_"):
        device = await session.scalar(
            select(Device).where(
                Device.auth_token_hash == hash_opaque_token(token),
                Device.status == "active",
            )
        )
        if device is None:
            raise HTTPException(status_code=401, detail="Invalid device credential.")
        user = await session.scalar(
            select(User).where(User.id == device.user_id, User.is_active.is_(True))
        )
        if user is None:
            raise HTTPException(status_code=401, detail="Invalid device credential.")
        return user

    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)
    return await get_current_user(credentials, session)


def _extract_websocket_auth(websocket: WebSocket) -> tuple[str | None, str | None]:
    """Extract bearer/device credential from Sec-WebSocket-Protocol or Authorization header."""
    offered_protocols = websocket.headers.get("sec-websocket-protocol", "").split(",")
    matched_protocol = next(
        (
            item.strip()
            for item in offered_protocols
            if item.strip().startswith("tyler-auth.")
        ),
        None,
    )
    if matched_protocol:
        token = matched_protocol[len("tyler-auth.") :].strip()
        return (token or None), matched_protocol

    auth_header = websocket.headers.get("authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        return (token or None), None

    return None, None


@router.websocket("/ws/sync")
async def websocket_sync(websocket: WebSocket) -> None:
    """Push periodic account deltas to a client using `tyler-auth.<token>` subprotocol or Bearer header."""
    token, matched_protocol = _extract_websocket_auth(websocket)
    if not token:
        await websocket.close(code=4401)
        return

    try:
        async with AsyncSessionLocal() as session:
            await _resolve_websocket_user(token, session)
    except HTTPException:
        await websocket.close(code=4401)
        return

    if matched_protocol:
        await websocket.accept(subprotocol=matched_protocol)
    else:
        await websocket.accept()
    cursor: str | None = None
    first_update = True

    try:
        while True:
            requested = False
            if not first_update:
                try:
                    message = await asyncio.wait_for(
                        websocket.receive_text(), timeout=SYNC_WS_POLL_SECONDS
                    )
                    try:
                        command = json.loads(message)
                    except json.JSONDecodeError:
                        command = {}
                    if isinstance(command, dict):
                        if command.get("type") == "sync":
                            cursor = command.get("cursor", cursor)
                            requested = True
                        elif command.get("type") == "ping":
                            await websocket.send_json({"type": "pong"})
                            continue
                except asyncio.TimeoutError:
                    pass

            async with AsyncSessionLocal() as session:
                user = await _resolve_websocket_user(token, session)
                try:
                    changes = await collect_sync_changes(
                        session, user, cursor=cursor, limit=200
                    )
                except HTTPException as exc:
                    await websocket.send_json({"type": "error", "detail": exc.detail})
                    if first_update:
                        await websocket.close(code=4400)
                        return
                    cursor = None
                    continue

            if first_update or requested or changes["has_changes"]:
                await websocket.send_json(changes)
            cursor = str(changes["next_cursor"])
            first_update = False
    except WebSocketDisconnect:
        return
    except HTTPException:
        try:
            await websocket.close(code=4401)
        except Exception:
            pass
    except Exception:
        logger.exception("Synchronization WebSocket failed")
        try:
            await websocket.close(code=1011)
        except Exception:
            pass
