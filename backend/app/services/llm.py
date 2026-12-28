"""
TYLER / JARVIS - Centralized LLM Router & Provider Abstraction
Supports:
  - Ollama Provider (Local / Self-hosted)
  - NVIDIA Provider (NVIDIA NIM / OpenAI-compatible API)
  - Gemini Provider (Google Generative AI)

Features:
  - Request-scoped LLMCallContext & LLMResult (no shared singleton state races)
  - TTL-cached provider health checks (avoids per-request network pings)
  - Task-aware routing & configurable provider priority
  - Bounded retries, timeouts, error classification, token & latency tracking
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from enum import Enum

import google.generativeai as genai
import httpx
import ollama as ollama_client

from app.core.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)


def _safe_provider_message(exc: Exception) -> str:
    """Return a sanitized error summary without exposing keys, tokens, or raw internals."""
    message = str(exc).lower()
    if any(
        token in message
        for token in (
            "401",
            "403",
            "unauthorized",
            "forbidden",
            "api key",
            "apikey",
            "secret",
            "bearer",
            "token",
        )
    ):
        return "provider authentication failed or misconfigured"
    if any(token in message for token in ("429", "rate limit", "quota", "exceeded")):
        return "provider rate limit exceeded"
    if any(
        token in message
        for token in ("not found", "404", "model_not_found", "unsupported")
    ):
        return "provider model unsupported or not found"
    if any(
        token in message
        for token in (
            "connect",
            "timeout",
            "unreachable",
            "econnrefused",
            "name resolution",
        )
    ):
        return "provider network connection failed"
    return "provider service unavailable"


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException, httpx.ConnectError)) or any(
        k in msg for k in ("timeout", "temporarily", "502", "503", "504", "connection")
    )


class TaskType(str, Enum):
    GENERAL_CHAT = "general_chat"
    VISION = "vision"
    MULTIMODAL = "multimodal"
    TOOL_CALLING = "tool_calling"
    CODING = "coding"
    SPECIALIZED = "specialized"
    VOICE = "voice"


@dataclass
class LLMCallContext:
    """Request-scoped mutable state so concurrent calls never race on the singleton."""

    provider_used: str | None = None
    model_used: str | None = None
    fallback_used: bool = False
    attempted_providers: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass
class LLMResult:
    """Complete generation output with per-call provenance and telemetry."""

    text: str
    provider_used: str
    model_used: str
    fallback_used: bool
    attempted_providers: list[str]
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None


# ─────────────────────────────────────────────
# Base Interface
# ─────────────────────────────────────────────
class BaseLLMProvider(ABC):
    name: str = "base"
    model_name: str = ""

    def __init__(self) -> None:
        self._health_cached_value: bool | None = None
        self._health_cached_until: float = 0.0
        self._cooldown_until: float = 0.0

    def mark_unhealthy(self, cooldown_seconds: float | None = None) -> None:
        ttl = cooldown_seconds if cooldown_seconds is not None else settings.llm_health_ttl_seconds
        now = time.monotonic()
        self._cooldown_until = now + ttl
        self._health_cached_value = False
        self._health_cached_until = now + ttl

    def mark_healthy(self) -> None:
        now = time.monotonic()
        self._cooldown_until = 0.0
        self._health_cached_value = True
        self._health_cached_until = now + settings.llm_health_ttl_seconds

    @abstractmethod
    async def _probe_availability(self) -> bool:
        ...

    async def is_available(self, bypass_cache: bool = False) -> bool:
        now = time.monotonic()
        if not bypass_cache:
            if now < self._cooldown_until:
                return False
            if self._health_cached_value is not None and now < self._health_cached_until:
                return self._health_cached_value
        ok = await self._probe_availability()
        self._health_cached_value = ok
        self._health_cached_until = time.monotonic() + settings.llm_health_ttl_seconds
        return ok

    @abstractmethod
    async def generate(
        self, prompt: str, system: str = "", max_tokens: int | None = None
    ) -> str:
        ...

    @abstractmethod
    async def stream(
        self, prompt: str, system: str = "", max_tokens: int | None = None
    ) -> AsyncGenerator[str, None]:
        ...

    def supports_task(self, task_type: str) -> bool:
        return True


# ─────────────────────────────────────────────
# Gemini Provider
# ─────────────────────────────────────────────
class GeminiProvider(BaseLLMProvider):
    name = "gemini"

    def __init__(self) -> None:
        super().__init__()
        self.model_name = (settings.gemini_model or "gemini-1.5-flash").strip()
        self.api_key = (settings.gemini_api_key or "").strip()
        if self.api_key:
            genai.configure(api_key=self.api_key)
        self.model = None
        if self.api_key and self.model_name:
            self.model = genai.GenerativeModel(
                model_name=self.model_name,
                generation_config={
                    "temperature": 0.7,
                    "max_output_tokens": 2048,
                },
            )

    def supports_task(self, task_type: str) -> bool:
        return True

    async def _probe_availability(self) -> bool:
        if not self.api_key or not self.model_name or self.model is None:
            return False
        # Do not ping external non-API domains on every request; trust valid configuration
        # unless recent calls triggered a cooldown via mark_unhealthy().
        return time.monotonic() >= self._cooldown_until

    def _build_model_and_prompt(
        self, prompt: str, system: str, max_tokens: int | None
    ) -> tuple[object, str]:
        if self.model is None:
            raise RuntimeError(
                "Gemini provider is missing API key or model configuration."
            )
        if max_tokens is None and not system:
            return self.model, prompt

        gen_cfg = {
            "temperature": 0.7,
            "max_output_tokens": max_tokens if max_tokens and max_tokens > 0 else 2048,
        }
        try:
            model = genai.GenerativeModel(
                model_name=self.model_name,
                generation_config=gen_cfg,
                system_instruction=system or None,
            )
            return model, prompt
        except TypeError:
            full_prompt = f"{system}\n\n{prompt}" if system else prompt
            return self.model, full_prompt

    async def generate(
        self, prompt: str, system: str = "", max_tokens: int | None = None
    ) -> str:
        model, effective_prompt = self._build_model_and_prompt(
            prompt, system, max_tokens
        )
        try:
            response = await asyncio.wait_for(
                model.generate_content_async(effective_prompt),
                timeout=settings.llm_timeout_seconds,
            )
            if not response or not hasattr(response, "text") or not response.text:
                raise RuntimeError("Gemini returned an empty response.")
            self.mark_healthy()
            return response.text
        except Exception as exc:
            self.mark_unhealthy()
            logger.warning("Gemini generation failed: %s", _safe_provider_message(exc))
            raise RuntimeError(
                f"Gemini is unavailable: {_safe_provider_message(exc)}"
            ) from exc

    async def stream(
        self, prompt: str, system: str = "", max_tokens: int | None = None
    ) -> AsyncGenerator[str, None]:
        model, effective_prompt = self._build_model_and_prompt(
            prompt, system, max_tokens
        )
        try:
            stream_coro = model.generate_content_async(effective_prompt, stream=True)
            async for chunk in await asyncio.wait_for(
                stream_coro, timeout=settings.llm_timeout_seconds
            ):
                if chunk and hasattr(chunk, "text") and chunk.text:
                    yield chunk.text
            self.mark_healthy()
        except Exception as exc:
            self.mark_unhealthy()
            logger.warning("Gemini streaming failed: %s", _safe_provider_message(exc))
            raise RuntimeError(
                f"Gemini streaming unavailable: {_safe_provider_message(exc)}"
            ) from exc


# ─────────────────────────────────────────────
# NVIDIA NIM Provider (OpenAI-compatible)
# ─────────────────────────────────────────────
class NVIDIAProvider(BaseLLMProvider):
    name = "nvidia"

    def __init__(self) -> None:
        super().__init__()
        self.api_key = (settings.nvidia_api_key or "").strip()
        self.base_url = (
            (settings.nvidia_base_url or "https://integrate.api.nvidia.com/v1")
            .strip()
            .rstrip("/")
        )
        self.model_name = (
            settings.nvidia_model or "meta/llama-3.1-70b-instruct"
        ).strip()

    def supports_task(self, task_type: str) -> bool:
        model_lower = self.model_name.lower()
        if task_type in (TaskType.VISION.value, TaskType.MULTIMODAL.value):
            return any(k in model_lower for k in ("vision", "vl", "multimodal", "neva"))
        if task_type == TaskType.TOOL_CALLING.value:
            # Structured JSON tool prompts work with instruct models as well
            return True
        return True

    async def _probe_availability(self) -> bool:
        if not self.api_key or not self.model_name:
            return False
        try:
            headers = {"Authorization": f"Bearer {self.api_key}"}
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.base_url}/models", headers=headers)
                if response.status_code in (200, 204):
                    data = response.json()
                    model_ids = [
                        m.get("id") for m in data.get("data", []) if isinstance(m, dict)
                    ]
                    return not model_ids or self.model_name in model_ids
                return False
        except Exception as exc:
            logger.warning("NVIDIA unavailable: %s", _safe_provider_message(exc))
            return False

    async def generate(
        self, prompt: str, system: str = "", max_tokens: int | None = None
    ) -> str:
        if not self.api_key or not self.model_name:
            raise RuntimeError(
                "NVIDIA provider is missing API key or model configuration."
            )

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": max_tokens if max_tokens and max_tokens > 0 else 2048,
        }

        try:
            async with httpx.AsyncClient(timeout=settings.llm_timeout_seconds) as client:
                response = await client.post(
                    f"{self.base_url}/chat/completions", headers=headers, json=payload
                )
                if response.status_code != 200:
                    raise RuntimeError(f"NVIDIA API status code {response.status_code}")
                data = response.json()
                self.mark_healthy()
                return data["choices"][0]["message"]["content"]
        except Exception as exc:
            self.mark_unhealthy()
            logger.warning("NVIDIA generation failed: %s", _safe_provider_message(exc))
            raise RuntimeError(
                f"NVIDIA provider unavailable: {_safe_provider_message(exc)}"
            ) from exc

    async def stream(
        self, prompt: str, system: str = "", max_tokens: int | None = None
    ) -> AsyncGenerator[str, None]:
        if not self.api_key or not self.model_name:
            raise RuntimeError(
                "NVIDIA provider is missing API key or model configuration."
            )

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": max_tokens if max_tokens and max_tokens > 0 else 2048,
            "stream": True,
        }

        try:
            async with httpx.AsyncClient(timeout=settings.llm_timeout_seconds) as client:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                ) as response:
                    if response.status_code != 200:
                        raise RuntimeError(
                            f"NVIDIA stream status code {response.status_code}"
                        )
                    async for line in response.aiter_lines():
                        line = line.strip()
                        if not line or line.startswith(":"):
                            continue
                        if line.startswith("data: "):
                            data_str = line[6:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                data_json = json.loads(data_str)
                                content = data_json["choices"][0]["delta"].get(
                                    "content"
                                )
                                if content:
                                    yield content
                            except json.JSONDecodeError:
                                continue
            self.mark_healthy()
        except Exception as exc:
            self.mark_unhealthy()
            logger.warning("NVIDIA streaming failed: %s", _safe_provider_message(exc))
            raise RuntimeError(
                f"NVIDIA provider streaming unavailable: {_safe_provider_message(exc)}"
            ) from exc


# ─────────────────────────────────────────────
# Ollama Provider (Local / Self-hosted)
# ─────────────────────────────────────────────
class OllamaProvider(BaseLLMProvider):
    name = "ollama"

    def __init__(self) -> None:
        super().__init__()
        host = settings.ollama_base_url
        if "localhost" in host:
            host = host.replace("localhost", "127.0.0.1")
        self.client = ollama_client.AsyncClient(host=host)
        self.model_name = settings.ollama_model

    def supports_task(self, task_type: str) -> bool:
        if task_type in (TaskType.VISION.value, TaskType.MULTIMODAL.value):
            return any(k in self.model_name.lower() for k in ("llava", "vision", "vl"))
        return True

    async def _probe_availability(self) -> bool:
        base_url = settings.ollama_base_url.rstrip("/")
        urls_to_try = [base_url]
        if "localhost" in base_url:
            urls_to_try.append(base_url.replace("localhost", "127.0.0.1"))

        for url in urls_to_try:
            try:
                async with httpx.AsyncClient(timeout=3.0) as client:
                    response = await client.get(f"{url}/api/tags", timeout=3.0)
                    if response.status_code == 200:
                        data = response.json()
                        models = data.get("models", [])
                        installed = [
                            m.get("name", "") for m in models if isinstance(m, dict)
                        ]
                        if self.model_name in installed or any(
                            name.startswith(f"{self.model_name}:") for name in installed
                        ):
                            return True
            except Exception as exc:
                logger.debug(
                    "Ollama check failed for %s: %s", url, _safe_provider_message(exc)
                )
                continue

        return False

    async def generate(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int | None = None,
        num_predict: int = -1,
    ) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        effective_limit = max_tokens if max_tokens and max_tokens > 0 else num_predict
        options: dict = {
            "keep_alive": "60m",
            "num_ctx": 2048,
        }
        if effective_limit and effective_limit > 0:
            options["num_predict"] = effective_limit

        try:
            response = await asyncio.wait_for(
                self.client.chat(
                    model=self.model_name,
                    messages=messages,
                    options=options,
                ),
                timeout=settings.llm_timeout_seconds,
            )
            self.mark_healthy()
            if isinstance(response, dict):
                return response["message"]["content"]
            return response.message.content
        except Exception as exc:
            self.mark_unhealthy()
            logger.warning("Ollama generation failed: %s", _safe_provider_message(exc))
            raise RuntimeError(
                f"Ollama is unavailable or model is not installed: {_safe_provider_message(exc)}"
            ) from exc

    async def stream(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int | None = None,
        num_predict: int = -1,
    ) -> AsyncGenerator[str, None]:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        effective_limit = max_tokens if max_tokens and max_tokens > 0 else num_predict
        options: dict = {
            "keep_alive": "60m",
            "num_ctx": 2048,
        }
        if effective_limit and effective_limit > 0:
            options["num_predict"] = effective_limit

        try:
            async for chunk in await asyncio.wait_for(
                self.client.chat(
                    model=self.model_name,
                    messages=messages,
                    stream=True,
                    options=options,
                ),
                timeout=settings.llm_timeout_seconds,
            ):
                content = (
                    chunk["message"]["content"]
                    if isinstance(chunk, dict)
                    else chunk.message.content
                )
                if content:
                    yield content
            self.mark_healthy()
        except Exception as exc:
            self.mark_unhealthy()
            logger.warning("Ollama streaming failed: %s", _safe_provider_message(exc))
            raise RuntimeError(
                f"Ollama streaming unavailable: {_safe_provider_message(exc)}"
            ) from exc


# ─────────────────────────────────────────────
# Centralized AI Router & LLM Service
# ─────────────────────────────────────────────
class LLMService:
    def __init__(self) -> None:
        self.gemini = GeminiProvider()
        self.nvidia = NVIDIAProvider()
        self.ollama = OllamaProvider()

        self._providers: dict[str, BaseLLMProvider] = {
            "gemini": self.gemini,
            "nvidia": self.nvidia,
            "ollama": self.ollama,
        }

        # Informational last-seen fields (never rely on these for per-request correctness;
        # use LLMCallContext / LLMResult instead).
        self.last_provider_used: str | None = None
        self.last_model_used: str | None = None
        self.last_fallback_info: dict | None = None

    def detect_task_type(self, prompt: str, system: str = "") -> str:
        text = f"{system} {prompt}".lower()
        if any(k in text for k in ("image", "photo", "picture", "visual", "vision")):
            return TaskType.VISION.value
        if any(k in text for k in ("function_call", "tool_call", "json_schema")):
            return TaskType.TOOL_CALLING.value
        if any(
            k in text
            for k in (
                "```",
                "def ",
                "class ",
                "function ",
                "import ",
                "python",
                "javascript",
                "code",
                "debug",
                "refactor",
                "algorithm",
            )
        ):
            return TaskType.CODING.value
        if any(k in text for k in ("solve math", "equation", "proof", "specialized")):
            return TaskType.SPECIALIZED.value
        return TaskType.GENERAL_CHAT.value

    def get_provider_chain(
        self,
        task_type: str = TaskType.GENERAL_CHAT.value,
        provider_override: str | None = None,
    ) -> list[BaseLLMProvider]:
        configured_provider = (
            provider_override or settings.active_default_provider
        ).lower()

        if configured_provider in self._providers:
            primary = self._providers[configured_provider]
            chain = [primary]
            for p_name, p_inst in self._providers.items():
                if p_name != configured_provider:
                    chain.append(p_inst)
            return chain

        # Task-aware priority in auto mode:
        if task_type in (TaskType.VISION.value, TaskType.MULTIMODAL.value):
            return [self.gemini, self.nvidia, self.ollama]
        if task_type in (TaskType.TOOL_CALLING.value, TaskType.SPECIALIZED.value):
            return [self.nvidia, self.gemini, self.ollama]
        # GENERAL_CHAT, CODING, VOICE prioritize local Ollama first, then NVIDIA -> Gemini
        return [self.ollama, self.nvidia, self.gemini]

    async def generate_with_meta(
        self,
        prompt: str,
        system: str = "",
        task_type: str | None = None,
        provider_override: str | None = None,
        max_tokens: int | None = None,
        context: LLMCallContext | None = None,
    ) -> LLMResult:
        ctx = context or LLMCallContext()
        resolved_task = task_type or self.detect_task_type(prompt, system)
        chain = self.get_provider_chain(resolved_task, provider_override)

        attempted: list[str] = []
        last_error: Exception | None = None
        t0 = time.perf_counter()

        for provider in chain:
            if not provider.supports_task(resolved_task):
                logger.info(
                    "Skipping %s for task %s (capability unsupported)",
                    provider.name,
                    resolved_task,
                )
                continue

            if not await provider.is_available():
                logger.info(
                    "Skipping %s for task %s (not reachable/configured)",
                    provider.name,
                    resolved_task,
                )
                continue

            attempted.append(provider.name)
            for attempt in range(2):  # 1 retry for transient errors
                try:
                    result_text = await provider.generate(
                        prompt, system, max_tokens=max_tokens
                    )
                    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                    in_tok = max(1, (len(system) + len(prompt)) // 4)
                    out_tok = max(1, len(result_text) // 4)

                    ctx.provider_used = provider.name
                    ctx.model_used = provider.model_name
                    ctx.fallback_used = len(attempted) > 1
                    ctx.attempted_providers = list(attempted)
                    ctx.latency_ms = latency_ms
                    ctx.input_tokens = in_tok
                    ctx.output_tokens = out_tok

                    self.last_provider_used = provider.name
                    self.last_model_used = provider.model_name
                    self.last_fallback_info = {
                        "fallback_used": ctx.fallback_used,
                        "primary_provider": attempted[0],
                        "actual_provider": provider.name,
                        "attempted_providers": list(attempted),
                    }

                    logger.info(
                        "LLM generate complete | provider=%s | model=%s | task=%s | latency=%.1fms | fallback=%s",
                        provider.name,
                        provider.model_name,
                        resolved_task,
                        latency_ms,
                        ctx.fallback_used,
                    )
                    return LLMResult(
                        text=result_text,
                        provider_used=provider.name,
                        model_used=provider.model_name,
                        fallback_used=ctx.fallback_used,
                        attempted_providers=list(attempted),
                        latency_ms=latency_ms,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                    )
                except Exception as exc:
                    last_error = exc
                    if attempt == 0 and _is_transient_error(exc):
                        await asyncio.sleep(0.25)
                        continue
                    logger.warning(
                        "Provider %s failed during generate: %s",
                        provider.name,
                        _safe_provider_message(exc),
                    )
                    break

        raise RuntimeError(
            "No available AI provider could fulfill the request."
        ) from last_error

    async def generate(
        self,
        prompt: str,
        system: str = "",
        task_type: str | None = None,
        provider_override: str | None = None,
        max_tokens: int | None = None,
        context: LLMCallContext | None = None,
    ) -> str:
        res = await self.generate_with_meta(
            prompt=prompt,
            system=system,
            task_type=task_type,
            provider_override=provider_override,
            max_tokens=max_tokens,
            context=context,
        )
        return res.text

    async def stream(
        self,
        prompt: str,
        system: str = "",
        task_type: str | None = None,
        provider_override: str | None = None,
        max_tokens: int | None = None,
        context: LLMCallContext | None = None,
    ) -> AsyncGenerator[str, None]:
        ctx = context or LLMCallContext()
        resolved_task = task_type or self.detect_task_type(prompt, system)
        chain = self.get_provider_chain(resolved_task, provider_override)

        attempted: list[str] = []
        last_error: Exception | None = None
        t0 = time.perf_counter()

        for provider in chain:
            if not provider.supports_task(resolved_task):
                logger.info(
                    "Skipping %s for task %s (capability unsupported)",
                    provider.name,
                    resolved_task,
                )
                continue

            if not await provider.is_available():
                logger.info(
                    "Skipping %s for task %s (not reachable/configured)",
                    provider.name,
                    resolved_task,
                )
                continue

            attempted.append(provider.name)
            try:
                first_token = True
                char_count = 0
                async for token in provider.stream(
                    prompt, system, max_tokens=max_tokens
                ):
                    if first_token:
                        ctx.provider_used = provider.name
                        ctx.model_used = provider.model_name
                        ctx.fallback_used = len(attempted) > 1
                        ctx.attempted_providers = list(attempted)

                        self.last_provider_used = provider.name
                        self.last_model_used = provider.model_name
                        self.last_fallback_info = {
                            "fallback_used": ctx.fallback_used,
                            "primary_provider": attempted[0],
                            "actual_provider": provider.name,
                            "attempted_providers": list(attempted),
                        }
                        first_token = False
                    char_count += len(token)
                    yield token

                ctx.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                ctx.input_tokens = max(1, (len(system) + len(prompt)) // 4)
                ctx.output_tokens = max(1, char_count // 4) if char_count else 0
                return
            except Exception as exc:
                logger.warning(
                    "Provider %s failed during stream: %s",
                    provider.name,
                    _safe_provider_message(exc),
                )
                last_error = exc
                continue

        raise RuntimeError(
            "No available AI provider could fulfill the request."
        ) from last_error

    async def status(self) -> dict:
        """Return fresh availability status of all providers."""
        return {
            "gemini_available": await self.gemini.is_available(bypass_cache=True),
            "nvidia_available": await self.nvidia.is_available(bypass_cache=True),
            "ollama_available": await self.ollama.is_available(bypass_cache=True),
            "active_provider": settings.active_default_provider,
            "last_provider_used": self.last_provider_used,
            "last_model_used": self.last_model_used,
        }


_llm_service: LLMService | None = None


def get_llm_service() -> LLMService:
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService()
    return _llm_service
