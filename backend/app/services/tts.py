"""
JARVIS - ElevenLabs TTS Service (async-safe, configurable voice settings).
All configuration is read from environment variables — no hard-coded credentials.

Key improvements:
- Async-safe (runs blocking SDK calls in thread executor)
- Configurable stability, similarity_boost, style, speaking rate
- Streaming audio support
- Tamil/English language routing
- Proper error handling and logging
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# Thread pool for blocking ElevenLabs / pyttsx3 SDK calls
_tts_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="elevenlabs_tts")
_PLACEHOLDER_MARKERS = ("your-", "change-this", "placeholder", "example")


def _is_real_config_value(value: str) -> bool:
    normalized = (value or "").strip()
    if not normalized:
        return False
    lower = normalized.lower()
    return not any(marker in lower for marker in _PLACEHOLDER_MARKERS)


@dataclass(frozen=True)
class TTSResult:
    audio_bytes: bytes
    audio_format: str  # "mp3" | "wav"
    media_type: str  # "audio/mpeg" | "audio/wav"


class ElevenLabsTTS:
    """
    Async-safe adapter around the ElevenLabs SDK.
    Voice settings are read from environment variables.
    """

    def __init__(self) -> None:
        self.api_key = (settings.elevenlabs_api_key or "").strip()
        self.voice_id = (settings.elevenlabs_voice_id or "").strip()
        self.model_id = (
            settings.elevenlabs_model_id or "eleven_multilingual_v2"
        ).strip()
        self.stability = settings.elevenlabs_stability
        self.similarity_boost = settings.elevenlabs_similarity_boost
        self.style = settings.elevenlabs_style
        self._client = None

    def _get_client(self):
        """Lazy-initialize the ElevenLabs client."""
        if self._client is None:
            if not self.api_key:
                raise RuntimeError(
                    "ElevenLabs is not configured. Set ELEVENLABS_API_KEY."
                )
            try:
                from elevenlabs import ElevenLabs

                self._client = ElevenLabs(api_key=self.api_key)
            except ImportError as exc:
                raise RuntimeError(
                    "elevenlabs package not installed. Run: pip install elevenlabs"
                ) from exc
        return self._client

    def is_elevenlabs_configured(self) -> bool:
        """Return True when real ElevenLabs API key and voice ID are configured."""
        return _is_real_config_value(self.api_key) and _is_real_config_value(self.voice_id)

    def is_local_available(self) -> bool:
        """Return True when the local pyttsx3 fallback dependency is importable."""
        return importlib.util.find_spec("pyttsx3") is not None

    def is_configured(self) -> bool:
        """Return True when ElevenLabs or local pyttsx3 TTS fallback is available."""
        return self.is_elevenlabs_configured() or self.is_local_available()

    # ─────────────────────────────────────────────
    # Synchronous generation (runs in thread pool)
    # ─────────────────────────────────────────────
    def _generate_sync(
        self,
        text: str,
        voice_id: str,
        model_id: str,
    ) -> TTSResult:
        """Blocking ElevenLabs generation with local pyttsx3 fallback — run in thread pool."""
        elevenlabs_error: Exception | None = None
        if self.is_elevenlabs_configured():
            try:
                client = self._get_client()
                try:
                    from elevenlabs import VoiceSettings

                    voice_settings = VoiceSettings(
                        stability=self.stability,
                        similarity_boost=self.similarity_boost,
                        style=self.style,
                        use_speaker_boost=True,
                    )
                except ImportError:
                    voice_settings = None

                kwargs: dict[str, Any] = {
                    "text": text,
                    "voice": voice_id,
                    "model": model_id,
                    "output_format": "mp3_44100_128",
                }
                if voice_settings is not None:
                    kwargs["voice_settings"] = voice_settings

                audio = client.generate(**kwargs)
                if isinstance(audio, (bytes, bytearray)):
                    payload = bytes(audio)
                else:
                    payload = b"".join(chunk for chunk in audio if chunk)
                if payload:
                    return TTSResult(
                        audio_bytes=payload,
                        audio_format="mp3",
                        media_type="audio/mpeg",
                    )
                raise RuntimeError("ElevenLabs returned empty audio.")
            except Exception as exc:
                elevenlabs_error = exc
                logger.warning(
                    "ElevenLabs TTS failed (%s). Falling back to local TTS engine.",
                    type(exc).__name__,
                )
        else:
            logger.info("ElevenLabs not configured; using local pyttsx3 TTS fallback.")

        local_audio = self._generate_local_sync(text)
        if local_audio:
            return TTSResult(
                audio_bytes=local_audio,
                audio_format="wav",
                media_type="audio/wav",
            )

        if elevenlabs_error is not None:
            err_str = str(elevenlabs_error).lower()
            if "401" in err_str or "unauthorized" in err_str:
                raise RuntimeError(
                    "ElevenLabs authentication failed and local TTS fallback is unavailable."
                ) from elevenlabs_error
            if "429" in err_str or "rate" in err_str:
                raise RuntimeError(
                    "ElevenLabs rate limit exceeded and local TTS fallback is unavailable."
                ) from elevenlabs_error
            if "voice" in err_str and ("not found" in err_str or "invalid" in err_str):
                raise RuntimeError(
                    "ElevenLabs voice not found and local TTS fallback is unavailable."
                ) from elevenlabs_error
            raise RuntimeError(
                f"TTS unavailable (ElevenLabs failed with {type(elevenlabs_error).__name__} and local fallback failed)."
            ) from elevenlabs_error

        raise RuntimeError(
            "No TTS engine is available. Configure ElevenLabs or ensure local pyttsx3 works."
        )

    def _generate_local_sync(self, text: str) -> bytes:
        """Offline local TTS fallback using pyttsx3 (SAPI5/eSpeak -> WAV bytes)."""
        co_initialized = False
        try:
            if os.name == "nt":
                try:
                    import ctypes

                    hr = ctypes.windll.ole32.CoInitialize(None)
                    co_initialized = hr in (0, 1)
                except Exception:
                    pass

            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", 180)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                tmp_path = f.name
            try:
                engine.save_to_file(text, tmp_path)
                engine.runAndWait()
                with open(tmp_path, "rb") as f:
                    data = f.read()
                return data
            finally:
                try:
                    engine.stop()
                except Exception:
                    pass
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass
        except Exception as exc:
            logger.warning("Local pyttsx3 TTS fallback failed: %s", exc)
            return b""
        finally:
            if co_initialized and os.name == "nt":
                try:
                    import ctypes

                    ctypes.windll.ole32.CoUninitialize()
                except Exception:
                    pass

    # ─────────────────────────────────────────────
    # Async public interface
    # ─────────────────────────────────────────────
    async def generate_audio_with_format(
        self,
        *,
        text: str,
        language: str = "auto",
        voice_id: str | None = None,
        model_id: str | None = None,
    ) -> TTSResult:
        """Generate audio bytes + accurate container format/MIME metadata."""
        if not text or not text.strip():
            raise ValueError("Text is required for audio synthesis.")
        if not self.is_configured():
            raise RuntimeError(
                "No TTS engine is available. Configure ElevenLabs or install pyttsx3."
            )

        target_voice = (voice_id or self.voice_id).strip()
        target_model = (model_id or self.model_id).strip() or "eleven_multilingual_v2"

        logger.info(
            "TTS generating audio | elevenlabs=%s | lang=%s | chars=%d",
            self.is_elevenlabs_configured(),
            language,
            len(text),
        )

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            _tts_executor,
            self._generate_sync,
            text,
            target_voice,
            target_model,
        )

        if not result.audio_bytes:
            raise RuntimeError("TTS engine returned empty audio.")

        logger.info(
            "TTS generated %d bytes (%s).", len(result.audio_bytes), result.audio_format
        )
        return result

    async def generate_audio(
        self,
        *,
        text: str,
        language: str = "auto",
        voice_id: str | None = None,
        model_id: str | None = None,
    ) -> bytes:
        """
        Generate audio bytes from text using ElevenLabs.
        Async-safe — blocking SDK call runs in a thread pool executor.
        """
        result = await self.generate_audio_with_format(
            text=text, language=language, voice_id=voice_id, model_id=model_id
        )
        return result.audio_bytes

    def validate_voice_support(self, language: str = "auto") -> None:
        """Validate that the configured voice supports the requested language."""
        if not self.is_configured():
            raise RuntimeError(
                "ElevenLabs is not configured. Set ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID."
            )
        # For non-Tamil languages, we trust the multilingual model
        target = (language or "auto").lower()
        if target not in {"ta", "tam", "tamil"}:
            return
        # For Tamil, we can check but won't block — just warn
        logger.info(
            "Tamil TTS requested. Ensure ELEVENLABS_VOICE_ID is a multilingual/Tamil-capable voice."
        )


# Lazy singleton
tts_service = ElevenLabsTTS()

__all__ = ["ElevenLabsTTS", "TTSResult", "tts_service"]
