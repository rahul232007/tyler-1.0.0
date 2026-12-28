"""Unit and API tests for ElevenLabs TTS and local pyttsx3 fallback."""

from types import SimpleNamespace

import pytest
from httpx import AsyncClient

from app.api.v1 import voice as voice_api
from app.services.tts import ElevenLabsTTS, TTSResult


@pytest.mark.asyncio
async def test_tts_uses_elevenlabs_when_configured(monkeypatch: pytest.MonkeyPatch):
    tts = ElevenLabsTTS()
    tts.api_key = "real-elevenlabs-key"
    tts.voice_id = "real-voice-id"

    fake_client = SimpleNamespace(generate=lambda **_kwargs: [b"ID3", b"-mp3-bytes"])
    monkeypatch.setattr(tts, "_get_client", lambda: fake_client)

    result = await tts.generate_audio_with_format(text="Hello Tyler", language="en")

    assert isinstance(result, TTSResult)
    assert result.audio_bytes == b"ID3-mp3-bytes"
    assert result.audio_format == "mp3"
    assert result.media_type == "audio/mpeg"


@pytest.mark.asyncio
async def test_tts_falls_back_to_local_when_elevenlabs_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
):
    tts = ElevenLabsTTS()
    tts.api_key = ""
    tts.voice_id = ""
    monkeypatch.setattr(tts, "is_local_available", lambda: True)
    monkeypatch.setattr(tts, "_generate_local_sync", lambda _text: b"RIFFxxxxWAVEfmt ")

    assert tts.is_elevenlabs_configured() is False
    assert tts.is_configured() is True

    result = await tts.generate_audio_with_format(text="Offline test", language="en")
    assert result.audio_bytes == b"RIFFxxxxWAVEfmt "
    assert result.audio_format == "wav"
    assert result.media_type == "audio/wav"


@pytest.mark.asyncio
async def test_tts_falls_back_to_local_when_elevenlabs_fails(
    monkeypatch: pytest.MonkeyPatch,
):
    tts = ElevenLabsTTS()
    tts.api_key = "real-elevenlabs-key"
    tts.voice_id = "real-voice-id"

    def _boom(**_kwargs):
        raise RuntimeError("429 rate limit exceeded")

    monkeypatch.setattr(tts, "_get_client", lambda: SimpleNamespace(generate=_boom))
    monkeypatch.setattr(tts, "_generate_local_sync", lambda _text: b"RIFFlocalWAV")

    result = await tts.generate_audio_with_format(text="Fallback test", language="en")
    assert result.audio_bytes == b"RIFFlocalWAV"
    assert result.audio_format == "wav"
    assert result.media_type == "audio/wav"


@pytest.mark.asyncio
async def test_tts_raises_structured_error_when_neither_available(
    monkeypatch: pytest.MonkeyPatch,
):
    tts = ElevenLabsTTS()
    tts.api_key = "your-elevenlabs-api-key-here"
    tts.voice_id = "your-voice-id-here"
    monkeypatch.setattr(tts, "is_local_available", lambda: False)

    assert tts.is_elevenlabs_configured() is False
    assert tts.is_configured() is False

    with pytest.raises(RuntimeError, match="No TTS engine is available"):
        await tts.generate_audio_with_format(text="Should fail gracefully", language="en")


@pytest.mark.asyncio
async def test_synthesize_endpoint_returns_503_when_tts_unavailable(
    client: AsyncClient,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(voice_api.tts_service, "is_configured", lambda: False)

    response = await client.post(
        "/api/v1/voice/synthesize",
        headers=auth_headers,
        data={"text": "Hello", "language": "en"},
    )
    assert response.status_code == 503
    assert "detail" in response.json() or "message" in response.json()


@pytest.mark.asyncio
async def test_synthesize_endpoint_returns_wav_content_type_on_fallback(
    client: AsyncClient,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(voice_api.tts_service, "is_configured", lambda: True)

    async def _fake_generate(**_kwargs):
        return TTSResult(
            audio_bytes=b"RIFFmockwavdata",
            audio_format="wav",
            media_type="audio/wav",
        )

    monkeypatch.setattr(
        voice_api.tts_service, "generate_audio_with_format", _fake_generate
    )

    response = await client.post(
        "/api/v1/voice/synthesize",
        headers=auth_headers,
        data={"text": "Hello", "language": "en"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/wav")
    assert response.headers.get("x-audio-format") == "wav"
    assert response.content == b"RIFFmockwavdata"
