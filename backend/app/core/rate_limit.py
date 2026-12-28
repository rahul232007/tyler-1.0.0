"""
TYLER / JARVIS - Sliding-window rate limiter.
Supports Redis-backed distributed rate limiting across multiple workers when
REDIS_URL is configured, with a bounded LRU/TTL in-memory fallback.
Validates X-Forwarded-For only from configured trusted proxies.
"""

from __future__ import annotations

import ipaddress
import logging
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# Ordered most-specific prefix first so sub-routes match accurately.
RATE_LIMIT_RULES: tuple[tuple[str, tuple[int, int]], ...] = (
    ("/api/v1/auth/login", (10, 60)),
    ("/api/v1/auth/register", (5, 60)),
    ("/api/v1/auth/refresh", (20, 60)),
    ("/api/v1/devices/pairing/claim", (5, 60)),
    ("/api/v1/devices/pairing/exchange", (15, 60)),
    ("/api/v1/devices/pairing", (10, 60)),
    ("/api/v1/voice/transcribe-microphone", (10, 60)),
    ("/api/v1/voice/transcribe", (20, 60)),
    ("/api/v1/voice/synthesize", (30, 60)),
    ("/api/v1/voice/stream", (20, 60)),
    ("/api/v1/voice/chat", (20, 60)),
    ("/api/v1/voice", (30, 60)),
    ("/api/v1/chat", (60, 60)),
    ("/api/v1/learning/practice/generate", (30, 60)),
    ("/api/v1/learning", (60, 60)),
    ("/api/v1/memories", (60, 60)),
    ("/api/v1/conversations", (60, 60)),
    ("/api/v1/documents", (20, 60)),
    ("/api/v1/devices", (60, 60)),
)

DEFAULT_LIMIT = (120, 60)
MAX_IN_MEMORY_KEYS = 10_000


def _parse_trusted_proxies(raw: str) -> list[ipaddress._BaseNetwork]:
    networks: list[ipaddress._BaseNetwork] = []
    for item in (raw or "").split(","):
        token = item.strip()
        if not token:
            continue
        try:
            networks.append(ipaddress.ip_network(token, strict=False))
        except ValueError:
            logger.warning("Ignoring invalid TRUSTED_PROXIES entry: %s", token)
    return networks


@dataclass
class _Window:
    requests: deque[float] = field(default_factory=deque)
    lock: Lock = field(default_factory=Lock)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Sliding-window per-IP rate limiter.
    Uses Redis sorted sets when REDIS_URL is configured and reachable;
    otherwise falls back to a bounded in-memory LRU sliding-window store.
    """

    def __init__(
        self,
        app,
        enabled: bool = True,
        redis_url: str | None = None,
        trusted_proxies: str | None = None,
    ) -> None:
        super().__init__(app)
        self.enabled = enabled
        self._redis_url = (
            redis_url if redis_url is not None else settings.redis_url
        ).strip()
        self._redis = None
        self._redis_unavailable_until = 0.0
        self._trusted_networks = _parse_trusted_proxies(
            trusted_proxies if trusted_proxies is not None else settings.trusted_proxies
        )
        self._windows: OrderedDict[str, _Window] = OrderedDict()
        self._store_lock = Lock()

    def _get_rule(self, path: str) -> tuple[str, int, int]:
        """Return (matched_prefix, max_requests, window_seconds) for path."""
        for prefix, (max_req, window_secs) in RATE_LIMIT_RULES:
            if path.startswith(prefix):
                return prefix, max_req, window_secs
        return "default", DEFAULT_LIMIT[0], DEFAULT_LIMIT[1]

    def _is_trusted_proxy(self, host: str) -> bool:
        try:
            addr = ipaddress.ip_address(host)
        except ValueError:
            return False
        return any(addr in net for net in self._trusted_networks)

    def _get_client_ip(self, request: Request) -> str:
        """Extract client IP, honoring X-Forwarded-For only from trusted proxies."""
        peer_ip = request.client.host if request.client else "unknown"
        if peer_ip != "unknown" and self._is_trusted_proxy(peer_ip):
            forwarded = request.headers.get("X-Forwarded-For")
            if forwarded:
                try:
                    forwarded_ips = [
                        str(ipaddress.ip_address(item.strip()))
                        for item in forwarded.split(",")
                    ]
                except ValueError:
                    return peer_ip
                for candidate in reversed(forwarded_ips):
                    if not self._is_trusted_proxy(peer_ip):
                        break
                    peer_ip = candidate
        return peer_ip

    async def _check_redis(
        self, key: str, max_requests: int, window_secs: int
    ) -> tuple[bool, int] | None:
        """Return (allowed, retry_after) using Redis, or None if unavailable."""
        if not self._redis_url:
            return None
        now_mono = time.monotonic()
        if now_mono < self._redis_unavailable_until:
            return None

        try:
            if self._redis is None:
                import redis.asyncio as aioredis

                self._redis = aioredis.from_url(
                    self._redis_url,
                    encoding="utf-8",
                    decode_responses=True,
                    socket_connect_timeout=1.0,
                    socket_timeout=1.0,
                )

            now_ms = int(time.time() * 1000)
            cutoff_ms = now_ms - (window_secs * 1000)
            redis_key = f"tyler:rl:{key}"
            member = f"{now_ms}:{uuid.uuid4().hex[:8]}"

            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.zremrangebyscore(redis_key, 0, cutoff_ms)
                pipe.zcard(redis_key)
                pipe.zadd(redis_key, {member: now_ms})
                pipe.expire(redis_key, window_secs + 1)
                results = await pipe.execute()

            current_count = int(results[1])
            if current_count >= max_requests:
                # Remove the speculative member we just added so blocked requests don't consume slots
                await self._redis.zrem(redis_key, member)
                oldest = await self._redis.zrange(redis_key, 0, 0, withscores=True)
                if oldest:
                    oldest_ms = int(oldest[0][1])
                    retry_after = max(1, int((oldest_ms + window_secs * 1000 - now_ms) / 1000))
                else:
                    retry_after = window_secs
                return False, retry_after
            return True, 0
        except Exception as exc:
            logger.warning(
                "Redis rate limiter unavailable (%s); falling back to bounded in-memory limiter.",
                type(exc).__name__,
            )
            self._redis_unavailable_until = now_mono + 30.0
            return None

    def _check_memory(
        self, key: str, max_requests: int, window_secs: int
    ) -> tuple[bool, int]:
        now = time.monotonic()
        with self._store_lock:
            window = self._windows.get(key)
            if window is None:
                while len(self._windows) >= MAX_IN_MEMORY_KEYS:
                    self._windows.popitem(last=False)
                window = _Window()
                self._windows[key] = window
            else:
                self._windows.move_to_end(key)

        with window.lock:
            cutoff = now - window_secs
            while window.requests and window.requests[0] < cutoff:
                window.requests.popleft()

            if len(window.requests) >= max_requests:
                retry_after = max(1, int(window_secs - (now - window.requests[0])))
                return False, retry_after

            window.requests.append(now)
            return True, 0

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        if not self.enabled:
            return await call_next(request)

        path = request.url.path
        if path in ("/", "/health", "/ready", "/docs", "/openapi.json", "/redoc"):
            return await call_next(request)

        client_ip = self._get_client_ip(request)
        prefix, max_requests, window_secs = self._get_rule(path)
        key = f"{client_ip}:{prefix}"

        redis_result = await self._check_redis(key, max_requests, window_secs)
        if redis_result is not None:
            allowed, retry_after = redis_result
        else:
            allowed, retry_after = self._check_memory(key, max_requests, window_secs)

        if not allowed:
            logger.warning(
                "Rate limit exceeded | ip=%s | rule=%s | limit=%d/%ds",
                client_ip[:45],
                prefix,
                max_requests,
                window_secs,
            )
            return JSONResponse(
                status_code=429,
                content={
                    "error": True,
                    "message": "Too many requests. Please slow down.",
                    "status_code": 429,
                    "retry_after_seconds": retry_after,
                },
                headers={"Retry-After": str(retry_after)},
            )

        return await call_next(request)
