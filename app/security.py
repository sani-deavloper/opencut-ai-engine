"""Security: API-key auth and a simple per-IP rate limiter."""
import hmac
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from . import config


def require_api_key(request: Request) -> None:
    """Dependency: every route except /health and /files/* needs the key.

    Accepted forms: `X-API-Key: <ENGINE_API_KEY>` header, or
    `Authorization: Bearer <ENGINE_API_KEY>`.
    """
    provided = request.headers.get("x-api-key", "")
    if not provided:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            provided = auth[7:].strip()
    if not config.ENGINE_API_KEY or not hmac.compare_digest(provided, config.ENGINE_API_KEY):
        raise HTTPException(status_code=401, detail="Missing or invalid API key.")


class RateLimiter:
    """Simple in-memory sliding-window limiter (per process, per IP)."""

    def __init__(self, limit_per_minute: int):
        self.limit = limit_per_minute
        self.hits: dict[str, deque] = defaultdict(deque)

    def check(self, ip: str) -> None:
        now = time.monotonic()
        window = self.hits[ip]
        while window and window[0] < now - 60:
            window.popleft()
        if len(window) >= self.limit:
            raise HTTPException(
                status_code=429,
                detail="Too many requests. Please wait a minute and try again.",
            )
        window.append(now)


rate_limiter = RateLimiter(config.RATE_LIMIT_PER_MINUTE)


def rate_limit(request: Request) -> None:
    rate_limiter.check(request.client.host if request.client else "unknown")
