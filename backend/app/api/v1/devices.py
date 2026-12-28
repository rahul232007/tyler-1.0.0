"""Authenticated device management and short-lived pairing endpoints."""

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select

from app.api.dependencies import CurrentDevice, CurrentUser, DatabaseSession
from app.core.config import get_settings
from app.core.security import generate_opaque_token, hash_opaque_token
from app.models import Device, DevicePairing
from app.schemas.device import (
    DeviceClaimRequest,
    DeviceClaimResponse,
    DeviceCredentialRequest,
    DeviceCredentialResponse,
    DevicePairingResponse,
    DevicePairingStatus,
    DeviceRead,
    DeviceRenameRequest,
)

router = APIRouter(prefix="/devices", tags=["Devices"])
settings = get_settings()
PAIRING_TTL = timedelta(minutes=10)


def _hash_pairing_code(code: str) -> str:
    return hmac.new(
        settings.secret_key.encode("utf-8"), code.encode("ascii"), hashlib.sha256
    ).hexdigest()


async def _owned_device(
    device_id: UUID, user_id: UUID, session: DatabaseSession
) -> Device:
    device = await session.scalar(
        select(Device).where(Device.id == device_id, Device.user_id == user_id)
    )
    if device is None:
        raise HTTPException(status_code=404, detail="Device not found.")
    return device


@router.post("/pairing", response_model=DevicePairingResponse)
async def create_pairing(
    current_user: CurrentUser, session: DatabaseSession
) -> DevicePairingResponse:
    """Create a short-lived code that a new client can use to request pairing."""
    code = f"{secrets.randbelow(100_000_000):08d}"
    expires_at = datetime.now(timezone.utc) + PAIRING_TTL
    pairing = DevicePairing(
        user_id=current_user.id,
        code_hash=_hash_pairing_code(code),
        expires_at=expires_at,
    )
    session.add(pairing)
    await session.flush()
    return DevicePairingResponse(
        pairing_id=pairing.id, code=code, expires_at=expires_at
    )


@router.post("/pairing/claim", response_model=DeviceClaimResponse)
async def claim_pairing(
    payload: DeviceClaimRequest, session: DatabaseSession
) -> DeviceClaimResponse:
    """Claim a pairing code and create a pending device awaiting owner approval."""
    now = datetime.now(timezone.utc)
    pairing = await session.scalar(
        select(DevicePairing)
        .where(
            DevicePairing.code_hash == _hash_pairing_code(payload.code),
            DevicePairing.expires_at > now,
            DevicePairing.claimed_at.is_(None),
        )
        .with_for_update()
    )
    if pairing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Pairing code is invalid, expired, or already used.",
        )

    device_id = uuid4()
    device = Device(
        id=device_id,
        user_id=pairing.user_id,
        name=payload.name.strip(),
        device_type=payload.device_type,
        hardware_id=payload.hardware_id,
        firmware_version=payload.firmware_version,
        status="pending",
    )
    claim_secret = generate_opaque_token("tyler_claim")
    pairing.device_id = device_id
    pairing.claim_secret_hash = hash_opaque_token(claim_secret)
    pairing.claimed_at = now
    session.add(device)
    await session.flush()
    return DeviceClaimResponse(
        pairing_id=pairing.id,
        claim_secret=claim_secret,
        expires_at=pairing.expires_at,
    )


@router.post("/pairing/{pairing_id}/approve", response_model=DeviceRead)
async def approve_pairing(
    pairing_id: UUID,
    current_user: CurrentUser,
    session: DatabaseSession,
) -> Device:
    """Approve a claimed device after the user confirms it in a trusted client."""
    pairing = await session.scalar(
        select(DevicePairing).where(
            DevicePairing.id == pairing_id,
            DevicePairing.user_id == current_user.id,
        )
    )
    now = datetime.now(timezone.utc)
    if (
        pairing is None
        or pairing.device_id is None
        or pairing.claimed_at is None
        or pairing.expires_at <= now
        or pairing.exchanged_at is not None
    ):
        raise HTTPException(status_code=404, detail="Pending pairing not found.")

    device = await session.scalar(
        select(Device).where(Device.id == pairing.device_id, Device.user_id == current_user.id)
    )
    if device is None or device.status != "pending":
        raise HTTPException(status_code=409, detail="Device is no longer pending.")

    pairing.approved_at = now
    device.status = "active"
    return device


@router.get("/pairing/{pairing_id}/status", response_model=DevicePairingStatus)
async def read_pairing_status(
    pairing_id: UUID,
    current_user: CurrentUser,
    session: DatabaseSession,
) -> DevicePairingStatus:
    """Read pairing progress for the authenticated account that started it."""
    pairing = await session.scalar(
        select(DevicePairing).where(
            DevicePairing.id == pairing_id,
            DevicePairing.user_id == current_user.id,
        )
    )
    if pairing is None:
        raise HTTPException(status_code=404, detail="Pairing not found.")
    now = datetime.now(timezone.utc)
    if pairing.exchanged_at is not None:
        pairing_status = "complete"
    elif pairing.approved_at is not None:
        pairing_status = "approved"
    elif pairing.claimed_at is not None:
        pairing_status = "claimed"
    elif pairing.expires_at <= now:
        pairing_status = "expired"
    else:
        pairing_status = "waiting"
    device = None
    if pairing.device_id is not None:
        device = await session.scalar(
            select(Device).where(Device.id == pairing.device_id)
        )
    return DevicePairingStatus(
        pairing_id=pairing.id,
        status=pairing_status,
        device=DeviceRead.model_validate(device) if device is not None else None,
    )


@router.post("/pairing/exchange", response_model=DeviceCredentialResponse)
async def exchange_pairing_credential(
    payload: DeviceCredentialRequest, session: DatabaseSession
) -> DeviceCredentialResponse:
    """Exchange an approved one-time claim secret for a revocable device credential."""
    now = datetime.now(timezone.utc)
    pairing = await session.scalar(
        select(DevicePairing)
        .where(
            DevicePairing.id == payload.pairing_id,
            DevicePairing.expires_at > now,
            DevicePairing.approved_at.is_not(None),
            DevicePairing.exchanged_at.is_(None),
        )
        .with_for_update()
    )
    if (
        pairing is None
        or not hmac.compare_digest(
            hash_opaque_token(payload.claim_secret), pairing.claim_secret_hash or ""
        )
        or pairing.device_id is None
    ):
        raise HTTPException(status_code=401, detail="Pairing credential is invalid.")

    device = await session.scalar(
        select(Device).where(Device.id == pairing.device_id, Device.status == "active")
    )
    if device is None:
        raise HTTPException(status_code=401, detail="Paired device is unavailable.")

    device_token = generate_opaque_token("tyler_device")
    device.auth_token_hash = hash_opaque_token(device_token)
    pairing.exchanged_at = now
    pairing.claim_secret_hash = None
    return DeviceCredentialResponse(device_id=device.id, device_token=device_token)


@router.get("/", response_model=list[DeviceRead])
async def list_devices(
    current_user: CurrentUser, session: DatabaseSession
) -> list[Device]:
    result = await session.scalars(
        select(Device)
        .where(Device.user_id == current_user.id)
        .order_by(Device.created_at.desc())
    )
    return list(result)


@router.get("/{device_id}", response_model=DeviceRead)
async def read_device(
    device_id: UUID, current_user: CurrentUser, session: DatabaseSession
) -> Device:
    return await _owned_device(device_id, current_user.id, session)


@router.patch("/{device_id}", response_model=DeviceRead)
async def rename_device(
    device_id: UUID,
    payload: DeviceRenameRequest,
    current_user: CurrentUser,
    session: DatabaseSession,
) -> Device:
    device = await _owned_device(device_id, current_user.id, session)
    if device.status == "revoked":
        raise HTTPException(status_code=409, detail="Revoked devices cannot be renamed.")
    device.name = payload.name.strip()
    return device


@router.delete("/{device_id}", status_code=status.HTTP_204_NO_CONTENT)
async def revoke_device(
    device_id: UUID, current_user: CurrentUser, session: DatabaseSession
) -> None:
    device = await _owned_device(device_id, current_user.id, session)
    device.status = "revoked"
    device.auth_token_hash = None


@router.post("/heartbeat")
async def device_heartbeat(
    current_device: CurrentDevice, session: DatabaseSession
) -> dict[str, object]:
    current_device.last_seen_at = datetime.now(timezone.utc)
    return {
        "device_id": current_device.id,
        "status": current_device.status,
        "last_seen_at": current_device.last_seen_at,
    }
