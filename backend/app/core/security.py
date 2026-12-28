"""Password hashing, JWT access tokens, and opaque refresh/device token helpers."""

import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from uuid import UUID

import bcrypt
from jose import JWTError, jwt

from app.core.config import get_settings

settings = get_settings()


def hash_password(password: str) -> str:
    """Hash a password securely using bcrypt."""
    pw_bytes = password.encode("utf-8")
    if len(pw_bytes) > 72:
        raise ValueError("Password must be at most 72 bytes.")
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(pw_bytes, salt).decode("utf-8")


def verify_password(password: str, password_hash: str | None) -> bool:
    """Verify a supplied password against a bcrypt hash."""
    if not password or not password_hash:
        return False
    pw_bytes = password.encode("utf-8")
    if len(pw_bytes) > 72:
        return False
    try:
        return bcrypt.checkpw(pw_bytes, password_hash.encode("utf-8"))
    except Exception:
        return False


def create_access_token(
    user_id: UUID,
    token_version: int,
    device_id: UUID | None = None,
) -> str:
    """Create a short-lived JWT signed with the configured secret key."""
    expires_at = datetime.now(timezone.utc) + timedelta(
        minutes=settings.access_token_expire_minutes
    )
    payload: dict = {"sub": str(user_id), "tv": token_version, "exp": expires_at}
    if device_id is not None:
        payload["did"] = str(device_id)
    return jwt.encode(payload, settings.secret_key, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> dict:
    """Decode and validate a signed JWT, raising JWTError when invalid."""
    return jwt.decode(token, settings.secret_key, algorithms=[settings.jwt_algorithm])


def generate_opaque_token(prefix: str = "tyler") -> str:
    """Generate a high-entropy opaque token for refresh or device credentials."""
    return f"{prefix}_{secrets.token_urlsafe(48)}"


def hash_opaque_token(token: str) -> str:
    """Return a SHA-256 hex digest of an opaque token for safe DB storage."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def verify_opaque_token(token: str, expected_hash: str | None) -> bool:
    """Constant-time verification of an opaque token against its SHA-256 hash."""
    if not token or not expected_hash:
        return False
    return secrets.compare_digest(hash_opaque_token(token), expected_hash)


__all__ = [
    "JWTError",
    "create_access_token",
    "decode_access_token",
    "generate_opaque_token",
    "hash_opaque_token",
    "hash_password",
    "verify_opaque_token",
    "verify_password",
]
