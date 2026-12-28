"""Reusable FastAPI dependencies for authenticated endpoints."""

from typing import Annotated
from uuid import UUID

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import decode_access_token, hash_opaque_token
from app.db.session import get_db_session
from app.models import Device, User

bearer_scheme = HTTPBearer(auto_error=False)
DatabaseSession = Annotated[AsyncSession, Depends(get_db_session)]


def authentication_error() -> HTTPException:
    """Return the same response for absent, invalid, and expired credentials."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate authentication credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    session: DatabaseSession,
) -> User:
    """Resolve a valid JWT to its active user and enforce token logout state."""
    if credentials is None:
        raise authentication_error()

    try:
        payload = decode_access_token(credentials.credentials)
        user_id = UUID(payload["sub"])
        token_version = int(payload["tv"])
    except (JWTError, KeyError, TypeError, ValueError):
        raise authentication_error()

    user = await session.scalar(select(User).where(User.id == user_id))
    if user is None or not user.is_active or user.token_version != token_version:
        raise authentication_error()
    return user


async def get_current_device(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    session: DatabaseSession,
) -> Device:
    """Resolve a valid, active device credential without granting user-wide access."""
    if credentials is None or not credentials.credentials.startswith("tyler_device_"):
        raise authentication_error()

    device = await session.scalar(
        select(Device).where(
            Device.auth_token_hash == hash_opaque_token(credentials.credentials),
            Device.status == "active",
        )
    )
    if device is None:
        raise authentication_error()
    return device


async def get_current_user_or_device(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    session: DatabaseSession,
) -> User:
    """Allow device credentials on explicitly scoped chat and sync routes."""
    if credentials and credentials.credentials.startswith("tyler_device_"):
        device = await session.scalar(
            select(Device).where(
                Device.auth_token_hash == hash_opaque_token(credentials.credentials),
                Device.status == "active",
            )
        )
        if device is None:
            raise authentication_error()
        user = await session.scalar(
            select(User).where(User.id == device.user_id, User.is_active.is_(True))
        )
        if user is None:
            raise authentication_error()
        request.state.auth_device_id = device.id
        return user

    request.state.auth_device_id = None
    return await get_current_user(credentials, session)


CurrentUser = Annotated[User, Depends(get_current_user)]
CurrentDevice = Annotated[Device, Depends(get_current_device)]
CurrentUserOrDevice = Annotated[User, Depends(get_current_user_or_device)]
