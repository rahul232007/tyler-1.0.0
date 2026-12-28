"""Registration, login, refresh-token rotation, logout, and current-user endpoints."""

import logging
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi import APIRouter, Body, HTTPException, status
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from app.api.dependencies import CurrentUser, DatabaseSession
from app.core.config import get_settings
from app.core.security import (
    create_access_token,
    generate_opaque_token,
    hash_opaque_token,
    hash_password,
    verify_password,
)
from app.models import RefreshToken, User
from app.schemas.auth import (
    LogoutRequest,
    MessageResponse,
    RefreshTokenRequest,
    TokenResponse,
    UserLogin,
    UserPublic,
    UserRegistration,
)
from app.schemas.user import UserPublicFull, UserUpdate

logger = logging.getLogger(__name__)
settings = get_settings()
router = APIRouter(prefix="/auth", tags=["Authentication"])


async def _issue_token_pair(
    session: DatabaseSession,
    user: User,
    token_family=None,
) -> TokenResponse:
    """Create a short-lived JWT access token and a persisted rotating refresh token."""
    raw_refresh = generate_opaque_token("tyler_rt")
    family = token_family or uuid4()
    expires_at = datetime.now(timezone.utc) + timedelta(
        days=settings.refresh_token_expire_days
    )
    session.add(
        RefreshToken(
            user_id=user.id,
            token_hash=hash_opaque_token(raw_refresh),
            token_family=family,
            expires_at=expires_at,
        )
    )
    await session.flush()
    return TokenResponse(
        access_token=create_access_token(user.id, user.token_version),
        refresh_token=raw_refresh,
        expires_in=settings.access_token_expire_minutes * 60,
    )


@router.post(
    "/register", response_model=UserPublic, status_code=status.HTTP_201_CREATED
)
async def register_user(payload: UserRegistration, session: DatabaseSession) -> User:
    """Register a user with a bcrypt password hash, never a plaintext password."""
    existing_user = await session.scalar(
        select(User).where(User.email == payload.email)
    )
    if existing_user is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user = User(
        email=payload.email,
        display_name=payload.display_name,
        password_hash=hash_password(payload.password),
    )
    session.add(user)
    try:
        await session.flush()
    except IntegrityError:
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )
    await session.refresh(user)
    logger.info("Audit: user registered user_id=%s", user.id)
    return user


@router.post("/login", response_model=TokenResponse)
async def login_user(payload: UserLogin, session: DatabaseSession) -> TokenResponse:
    """Authenticate a user and issue access + rotating refresh tokens."""
    user = await session.scalar(select(User).where(User.email == payload.email))
    if (
        user is None
        or not user.is_active
        or not verify_password(payload.password, user.password_hash)
    ):
        logger.warning("Audit: failed login attempt")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    logger.info("Audit: user login user_id=%s", user.id)
    return await _issue_token_pair(session, user)


@router.post("/refresh", response_model=TokenResponse)
async def refresh_access_token(
    payload: RefreshTokenRequest,
    session: DatabaseSession,
) -> TokenResponse:
    """Rotate a valid refresh token and revoke its family if reuse is detected."""
    token_hash = hash_opaque_token(payload.refresh_token)
    record = await session.scalar(
        select(RefreshToken).where(RefreshToken.token_hash == token_hash)
    )
    now = datetime.now(timezone.utc)

    if record is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired refresh token.",
        )

    if record.revoked_at is not None:
        # Token reuse detected — revoke entire token family
        await session.execute(
            update(RefreshToken)
            .where(
                RefreshToken.token_family == record.token_family,
                RefreshToken.revoked_at.is_(None),
            )
            .values(revoked_at=now)
        )
        logger.warning(
            "Audit: refresh token reuse detected for user_id=%s family=%s",
            record.user_id,
            record.token_family,
        )
        await session.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token has been revoked.",
        )

    if record.expires_at <= now:
        record.revoked_at = now
        await session.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired refresh token.",
        )

    user = await session.scalar(select(User).where(User.id == record.user_id))
    if user is None or not user.is_active:
        record.revoked_at = now
        await session.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired refresh token.",
        )

    consumed = await session.scalar(
        update(RefreshToken)
        .where(
            RefreshToken.id == record.id,
            RefreshToken.revoked_at.is_(None),
            RefreshToken.expires_at > now,
        )
        .values(revoked_at=now)
        .returning(RefreshToken.id)
    )
    if consumed is None:
        await session.execute(
            update(RefreshToken)
            .where(
                RefreshToken.token_family == record.token_family,
                RefreshToken.revoked_at.is_(None),
            )
            .values(revoked_at=now)
        )
        await session.commit()
        logger.warning(
            "Audit: concurrent refresh token reuse detected for user_id=%s family=%s",
            record.user_id,
            record.token_family,
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token has been revoked.",
        )
    logger.info("Audit: refresh token rotated user_id=%s", user.id)
    return await _issue_token_pair(session, user, token_family=record.token_family)


@router.get("/me", response_model=UserPublicFull)
async def read_current_user(current_user: CurrentUser) -> User:
    """Return the user and preferences represented by the supplied access token."""
    return current_user


@router.patch("/me", response_model=UserPublicFull)
async def update_current_user(
    payload: UserUpdate,
    current_user: CurrentUser,
    session: DatabaseSession,
) -> User:
    """Update display name or validated preferences for the authenticated user."""
    if payload.display_name is not None:
        current_user.display_name = (
            payload.display_name.strip() if payload.display_name else None
        )

    if payload.preferences is not None:
        existing_prefs = dict(current_user.preferences or {})
        existing_prefs.update(payload.preferences.model_dump(exclude_unset=True))
        current_user.preferences = existing_prefs

    await session.flush()
    await session.refresh(current_user)
    return current_user


@router.post("/logout", response_model=MessageResponse)
async def logout_user(
    current_user: CurrentUser,
    session: DatabaseSession,
    payload: LogoutRequest | None = Body(default=None),
) -> MessageResponse:
    """Invalidate active access tokens and revoke refresh tokens for this user."""
    now = datetime.now(timezone.utc)
    if payload and payload.refresh_token:
        token_hash = hash_opaque_token(payload.refresh_token)
        await session.execute(
            update(RefreshToken)
            .where(
                RefreshToken.user_id == current_user.id,
                RefreshToken.token_hash == token_hash,
                RefreshToken.revoked_at.is_(None),
            )
            .values(revoked_at=now)
        )
    else:
        await session.execute(
            update(RefreshToken)
            .where(
                RefreshToken.user_id == current_user.id,
                RefreshToken.revoked_at.is_(None),
            )
            .values(revoked_at=now)
        )
    current_user.token_version += 1
    logger.info("Audit: user logout user_id=%s", current_user.id)
    return MessageResponse(message="Logged out successfully.")
