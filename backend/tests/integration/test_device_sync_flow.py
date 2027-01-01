"""Integration coverage for device credentials, scoped APIs, and sync."""

import json
from uuid import UUID

import pytest
from app.api.v1 import chat as chat_api
from app.api.v1 import sync as sync_api
from app.api.v1 import voice as voice_api
from app.main import app
from app.models import Device, Message, User
from app.services.document_service import RAGChunk
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect


class _FakeLLM:
    def __init__(self):
        self.last_generate_kwargs = None

    async def generate(self, **_kwargs):
        self.last_generate_kwargs = _kwargs
        return "A response from the test assistant."

    async def stream(self, **_kwargs):
        self.last_stream_kwargs = _kwargs
        yield "A streamed response."


async def _pair_watch(
    client: AsyncClient, auth_headers: dict[str, str]
) -> tuple[str, str, str]:
    pairing_response = await client.post(
        "/api/v1/devices/pairing", headers=auth_headers
    )
    assert pairing_response.status_code == 200
    pairing = pairing_response.json()
    assert len(pairing["code"]) == 8

    claim_response = await client.post(
        "/api/v1/devices/pairing/claim",
        json={
            "code": pairing["code"],
            "name": "TYLER test watch",
            "device_type": "watch",
            "firmware_version": "test-1",
        },
    )
    assert claim_response.status_code == 200
    claim = claim_response.json()
    assert claim["pairing_id"] == pairing["pairing_id"]

    approved = await client.post(
        f"/api/v1/devices/pairing/{pairing['pairing_id']}/approve",
        headers=auth_headers,
    )
    assert approved.status_code == 200
    assert approved.json()["status"] == "active"

    exchanged = await client.post(
        "/api/v1/devices/pairing/exchange",
        json={
            "pairing_id": pairing["pairing_id"],
            "claim_secret": claim["claim_secret"],
        },
    )
    assert exchanged.status_code == 200
    assert exchanged.json()["device_id"] == approved.json()["id"]
    return pairing["pairing_id"], approved.json()["id"], exchanged.json()["device_token"]


@pytest.mark.asyncio
async def test_device_pairing_heartbeat_sync_and_revocation(
    client: AsyncClient,
    auth_headers: dict[str, str],
    db_session: AsyncSession,
):
    pairing_id, device_id, device_token = await _pair_watch(client, auth_headers)
    device_headers = {"Authorization": f"Bearer {device_token}"}

    status_response = await client.get(
        f"/api/v1/devices/pairing/{pairing_id}/status", headers=auth_headers
    )
    assert status_response.status_code == 200
    assert status_response.json()["status"] == "complete"

    listed = await client.get("/api/v1/devices/", headers=auth_headers)
    assert listed.status_code == 200
    assert any(item["id"] == device_id for item in listed.json())
    assert "auth_token_hash" not in listed.json()[0]

    heartbeat = await client.post("/api/v1/devices/heartbeat", headers=device_headers)
    assert heartbeat.status_code == 200
    assert heartbeat.json()["device_id"] == device_id

    delta = await client.get("/api/v1/sync", headers=device_headers)
    assert delta.status_code == 200
    assert delta.json()["next_cursor"]

    device = await db_session.scalar(select(Device).where(Device.id == UUID(device_id)))
    assert device is not None
    assert device.auth_token_hash is not None
    assert device.auth_token_hash != device_token
    assert any(item["id"] == device_id for item in delta.json()["devices"]), {
        "delta": delta.json(),
        "row_user_id": str(device.user_id),
        "row_updated_at": str(device.updated_at),
    }

    revoked = await client.delete(
        f"/api/v1/devices/{device_id}", headers=auth_headers
    )
    assert revoked.status_code == 204
    assert (await client.get("/api/v1/sync", headers=device_headers)).status_code == 401
    assert (
        await client.post("/api/v1/devices/heartbeat", headers=device_headers)
    ).status_code == 401


@pytest.mark.asyncio
async def test_device_scoped_chat_voice_and_idempotency(
    client: AsyncClient,
    auth_headers: dict[str, str],
    db_session: AsyncSession,
    background_session_factory,
    test_user: User,
    monkeypatch: pytest.MonkeyPatch,
):
    _, device_id, device_token = await _pair_watch(client, auth_headers)
    device_headers = {"Authorization": f"Bearer {device_token}"}

    conversation_response = await client.post(
        "/api/v1/conversations/",
        headers=auth_headers,
        json={"title": "Continue on watch"},
    )
    assert conversation_response.status_code == 201
    conversation_id = conversation_response.json()["id"]

    fake_llm = _FakeLLM()
    monkeypatch.setattr(chat_api, "get_llm_service", lambda: fake_llm)
    monkeypatch.setattr(
        chat_api, "get_relevant_memories", _empty_memories
    )
    monkeypatch.setattr(
        chat_api, "extract_memories_from_conversation", _no_extracted_memories
    )
    monkeypatch.setattr(voice_api, "get_llm_service", lambda: fake_llm)
    monkeypatch.setattr(voice_api, "get_relevant_memories", _empty_memories)
    monkeypatch.setattr(
        voice_api.stt_service,
        "transcribe_bytes_async",
        _fake_transcription,
    )
    monkeypatch.setattr(voice_api.tts_service, "is_configured", lambda: False)
    monkeypatch.setattr(voice_api, "AsyncSessionLocal", background_session_factory)
    rag_chunk = RAGChunk(
        document_id=UUID("00000000-0000-0000-0000-000000000123"),
        filename="watch-guide.txt",
        chunk_index=0,
        text="The watch battery charges using USB-C.",
        score=0.8,
    )

    async def _rag_search(*_args, **_kwargs):
        return [rag_chunk]

    monkeypatch.setattr(voice_api, "search_persisted_document_chunks", _rag_search)

    chat_payload = {
        "message": "Continue this on my watch.",
        "stream": False,
        "use_tools": False,
        "conversation_id": conversation_id,
        "idempotency_key": "device-chat-key-001",
        "iot_compact": True,
    }
    first_chat = await client.post(
        "/api/v1/chat/", headers=device_headers, json=chat_payload
    )
    assert first_chat.status_code == 200
    assert first_chat.json()["iot_compact"] is True
    assert first_chat.json()["rag_chunks"] == 0
    retry_chat = await client.post(
        "/api/v1/chat/", headers=device_headers, json=chat_payload
    )
    assert retry_chat.status_code == 200
    assert retry_chat.json()["response"] == first_chat.json()["response"]

    monkeypatch.setattr(chat_api, "search_persisted_document_chunks", _rag_search)
    rag_chat = await client.post(
        "/api/v1/chat/",
        headers=device_headers,
        json={
            "message": "How does the watch charge?",
            "conversation_id": conversation_id,
            "use_tools": False,
            "rag_enabled": True,
        },
    )
    assert rag_chat.status_code == 200
    assert rag_chat.json()["rag_chunks"] == 1
    assert rag_chat.json()["rag_sources"][0]["filename"] == "watch-guide.txt"
    assert rag_chat.json()["rag_status"] == "sources_found"
    assert rag_chat.json()["citation_validation"]["status"] == "uncited"
    assert "[UNTRUSTED_DATA source=local_rag]" in fake_llm.last_generate_kwargs["system"]
    assert "cite their numbered references" in fake_llm.last_generate_kwargs["system"]

    async def _no_rag_search(*_args, **_kwargs):
        return []

    monkeypatch.setattr(chat_api, "search_persisted_document_chunks", _no_rag_search)
    no_source_chat = await client.post(
        "/api/v1/chat/",
        headers=device_headers,
        json={
            "message": "What is in my uploaded guide?",
            "conversation_id": conversation_id,
            "use_tools": False,
            "rag_enabled": True,
        },
    )
    assert no_source_chat.status_code == 200
    assert no_source_chat.json()["rag_status"] == "no_relevant_sources"
    assert no_source_chat.json()["citation_validation"]["status"] == "no_sources"
    assert "No relevant uploaded-document passages were found" in fake_llm.last_generate_kwargs["system"]

    other_email = "other_" + device_id[:8] + "@jarvis.ai"
    assert (
        await client.post(
            "/api/v1/auth/register",
            json={"email": other_email, "password": "OtherPassword987!"},
        )
    ).status_code == 201
    other_login = await client.post(
        "/api/v1/auth/login",
        json={"email": other_email, "password": "OtherPassword987!"},
    )
    other_headers = {
        "Authorization": f"Bearer {other_login.json()['access_token']}"
    }
    other_conversation = await client.post(
        "/api/v1/conversations/",
        headers=other_headers,
        json={"title": "Other user's conversation"},
    )
    assert other_conversation.status_code == 201
    other_payload = {
        **chat_payload,
        "message": "A different account may reuse this key.",
        "conversation_id": other_conversation.json()["id"],
    }
    other_chat = await client.post(
        "/api/v1/chat/", headers=other_headers, json=other_payload
    )
    assert other_chat.status_code == 200

    voice_form = {
        "conversation_id": conversation_id,
        "language": "en",
        "idempotency_key": "device-voice-key-001",
        "rag_enabled": "true",
    }
    voice_file = {"audio_file": ("mock.wav", b"simulated audio input", "audio/wav")}
    voice_response = await client.post(
        "/api/v1/voice/chat",
        headers=device_headers,
        data=voice_form,
        files=voice_file,
    )
    assert voice_response.status_code == 200
    assert voice_response.json()["transcription"] == "A mocked watch request."
    assert voice_response.json()["audio_status"] == "unavailable"
    assert voice_response.json()["rag_chunks"] == 1
    assert voice_response.json()["rag_sources"][0]["filename"] == "watch-guide.txt"
    assert voice_response.json()["citation_validation"]["status"] == "uncited"
    assert "[UNTRUSTED_DATA source=local_rag]" in fake_llm.last_generate_kwargs["system"]

    stream_response = await client.post(
        "/api/v1/voice/stream",
        headers=device_headers,
        data={
            "conversation_id": conversation_id,
            "language": "en",
            "idempotency_key": "device-voice-stream-key-001",
            "rag_enabled": "true",
        },
        files=voice_file,
    )
    assert stream_response.status_code == 200
    stream_events = [
        json.loads(line.removeprefix("data: "))
        for line in stream_response.text.splitlines()
        if line.startswith("data: ")
    ]
    source_event = next(event for event in stream_events if event["type"] == "sources")
    done_event = next(event for event in stream_events if event["type"] == "done")
    assert source_event["sources"][0]["filename"] == "watch-guide.txt"
    assert done_event["rag_chunks"] == 1
    assert done_event["rag_status"] == "sources_found"
    assert done_event["citation_validation"]["status"] == "uncited"

    monkeypatch.setattr(voice_api, "search_persisted_document_chunks", _no_rag_search)
    no_source_stream = await client.post(
        "/api/v1/voice/stream",
        headers=device_headers,
        data={
            "conversation_id": conversation_id,
            "language": "en",
            "idempotency_key": "device-voice-no-source-key-001",
            "rag_enabled": "true",
        },
        files=voice_file,
    )
    no_source_events = [
        json.loads(line.removeprefix("data: "))
        for line in no_source_stream.text.splitlines()
        if line.startswith("data: ")
    ]
    no_source_transcription = next(
        event for event in no_source_events if event["type"] == "transcription"
    )
    no_source_done = next(event for event in no_source_events if event["type"] == "done")
    assert no_source_transcription["rag_status"] == "no_relevant_sources"
    assert no_source_done["citation_validation"]["status"] == "no_sources"
    assert "No relevant uploaded-document passages were found" in fake_llm.last_stream_kwargs["system"]
    await chat_api.drain_background_tasks()

    for key in ("device-chat-key-001", "device-voice-key-001"):
        messages = list(
            await db_session.scalars(
                select(Message).where(
                    Message.user_id == test_user.id,
                    Message.idempotency_key == key,
                )
            )
        )
        assert sorted(message.role for message in messages) == ["assistant", "user"]
        assert all(str(message.device_id) == device_id for message in messages)

    assert (
        await client.get("/api/v1/memories/", headers=device_headers)
    ).status_code == 401

    initial_delta = await client.get("/api/v1/sync", headers=auth_headers)
    assert initial_delta.status_code == 200
    assert any(item["id"] == conversation_id for item in initial_delta.json()["conversations"])
    assert any(
        item["idempotency_key"] == "device-chat-key-001"
        and item["device_id"] == device_id
        for item in initial_delta.json()["messages"]
    )
    deleted = await client.delete(
        f"/api/v1/conversations/{conversation_id}", headers=auth_headers
    )
    assert deleted.status_code == 204
    after_delete = await client.get(
        "/api/v1/sync",
        headers=auth_headers,
        params={"cursor": initial_delta.json()["next_cursor"]},
    )
    assert after_delete.status_code == 200
    assert any(
        event["entity_type"] == "conversation"
        and event["action"] == "delete"
        for event in after_delete.json()["events"]
    )


@pytest.mark.asyncio
async def test_websocket_sync_authentication_and_delta_flow(
    client: AsyncClient,
    auth_headers: dict[str, str],
    background_session_factory,
    monkeypatch: pytest.MonkeyPatch,
):
    _, device_id, device_token = await _pair_watch(client, auth_headers)
    conv_res = await client.post(
        "/api/v1/conversations/",
        headers=auth_headers,
        json={"title": "WS Sync Thread"},
    )
    assert conv_res.status_code == 201
    conv_id = conv_res.json()["id"]

    monkeypatch.setattr(sync_api, "AsyncSessionLocal", background_session_factory)
    user_token = auth_headers["Authorization"].split(" ", 1)[1]

    with TestClient(app) as sync_client:
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with sync_client.websocket_connect("/api/v1/ws/sync"):
                pass
        assert exc_info.value.code == 4401

        with pytest.raises(WebSocketDisconnect) as bad_exc:
            with sync_client.websocket_connect(
                "/api/v1/ws/sync",
                subprotocols=["tyler-auth.invalid-token"],
            ):
                pass
        assert bad_exc.value.code == 4401

        with sync_client.websocket_connect(
            "/api/v1/ws/sync",
            subprotocols=[f"tyler-auth.{user_token}"],
        ) as ws:
            initial = ws.receive_json()
            assert "next_cursor" in initial
            assert any(item["id"] == conv_id for item in initial["conversations"])

            ws.send_json({"type": "ping"})
            assert ws.receive_json() == {"type": "pong"}

            ws.send_json({"type": "sync", "cursor": initial["next_cursor"]})
            delta = ws.receive_json()
            assert delta["has_changes"] is False
            assert delta["conversations"] == []

        with sync_client.websocket_connect(
            "/api/v1/ws/sync",
            subprotocols=[f"tyler-auth.{device_token}"],
        ) as device_ws:
            device_initial = device_ws.receive_json()
            assert any(item["id"] == device_id for item in device_initial["devices"])


async def _empty_memories(**_kwargs):
    return []


async def _no_extracted_memories(*_args, **_kwargs):
    return []


async def _fake_transcription(*_args, **_kwargs):
    return {"text": "A mocked watch request.", "language": "en"}
