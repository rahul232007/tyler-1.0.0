"""Request and response models for device pairing and management."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class DeviceClaimRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(pattern=r"^\d{8}$")
    name: str = Field(min_length=1, max_length=120)
    device_type: Literal["watch", "android", "desktop", "other"]
    hardware_id: str | None = Field(default=None, max_length=255)
    firmware_version: str | None = Field(default=None, max_length=50)


class DeviceClaimResponse(BaseModel):
    pairing_id: UUID
    claim_secret: str
    expires_at: datetime


class DevicePairingResponse(BaseModel):
    pairing_id: UUID
    code: str
    expires_at: datetime


class DeviceCredentialRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pairing_id: UUID
    claim_secret: str = Field(min_length=20, max_length=512)


class DeviceCredentialResponse(BaseModel):
    device_id: UUID
    device_token: str


class DeviceRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    device_type: str
    hardware_id: str | None
    firmware_version: str | None
    status: str
    last_seen_at: datetime | None
    created_at: datetime
    updated_at: datetime


class DeviceRenameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)


class DevicePairingStatus(BaseModel):
    pairing_id: UUID
    status: Literal["waiting", "claimed", "approved", "complete", "expired"]
    device: DeviceRead | None = None
