from starlette.requests import Request

from app.core.rate_limit import RateLimitMiddleware


def _request(peer_ip: str, forwarded_for: str | None = None) -> Request:
    headers = []
    if forwarded_for is not None:
        headers.append((b"x-forwarded-for", forwarded_for.encode()))
    return Request(
        {
            "type": "http",
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/",
            "raw_path": b"/",
            "query_string": b"",
            "headers": headers,
            "client": (peer_ip, 1234),
            "server": ("localhost", 80),
        }
    )


def _middleware() -> RateLimitMiddleware:
    return RateLimitMiddleware(
        app=None,
        redis_url="",
        trusted_proxies="10.0.0.0/8,127.0.0.1/32",
    )


def test_ignores_forwarded_header_from_untrusted_peer():
    middleware = _middleware()

    assert (
        middleware._get_client_ip(_request("198.51.100.10", "203.0.113.20"))
        == "198.51.100.10"
    )


def test_uses_rightmost_untrusted_address_from_trusted_proxy_chain():
    middleware = _middleware()

    assert (
        middleware._get_client_ip(
            _request("10.0.0.3", "198.51.100.77, 203.0.113.20")
        )
        == "203.0.113.20"
    )


def test_ignores_malformed_forwarded_chain():
    middleware = _middleware()

    assert (
        middleware._get_client_ip(_request("10.0.0.3", "spoofed, 203.0.113.20"))
        == "10.0.0.3"
    )
