"""
OcuLens AI — Security Controls: API-key enforcement, rate limiting and security headers.

Authentication behavior:
- When ``OCULENS_API_KEY`` is configured, protected endpoints always require a
  matching ``X-API-Key`` or ``Authorization: Bearer`` header.
- When no key is configured and ``OCULENS_REQUIRE_API_KEY`` is enabled, protected
  endpoints fail closed with HTTP 503 unless ``OCULENS_ALLOW_PUBLIC_DEMO=true``.
- Development defaults may leave API-key enforcement disabled. Production defaults
  enable it. Public demo mode is only for non-sensitive demonstration data.

Rate limiting uses an in-memory per-process sliding window. It is a basic abuse
control, not a replacement for gateway-level rate limiting in multi-worker setups.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import deque
from typing import Deque, Dict, Optional

from fastapi import HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, Response


class SlidingWindowRateLimiter:
    """In-memory thread-safe per-IP sliding window rate limiter."""

    def __init__(self, max_requests_per_minute: int = 60) -> None:
        self.max_requests = max(0, int(max_requests_per_minute))
        self._lock = threading.Lock()
        self._hits: Dict[str, Deque[float]] = {}

    def check(self, client_key: str) -> tuple[bool, int, int]:
        """Return (allowed, remaining, retry_after_seconds)."""
        if self.max_requests <= 0:
            return True, 999, 0

        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            dq = self._hits.setdefault(client_key, deque())
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                retry_after = max(1, int(60.0 - (now - dq[0])) + 1)
                return False, 0, retry_after
            dq.append(now)
            remaining = max(0, self.max_requests - len(dq))
            return True, remaining, 0


class SecurityAndRateLimitMiddleware(BaseHTTPMiddleware):
    """Applies security headers and sliding-window rate limiting on `/api/` routes."""

    def __init__(self, app, rate_limit_per_min: int = 60) -> None:
        super().__init__(app)
        self.limiter = SlidingWindowRateLimiter(max_requests_per_minute=rate_limit_per_min)

    async def dispatch(self, request: Request, call_next) -> Response:
        path = request.url.path
        remaining: Optional[int] = None

        if path.startswith("/api/"):
            forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
            client_ip = forwarded or (request.client.host if request.client else "unknown")
            allowed, remaining, retry_after = self.limiter.check(client_ip)
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Please wait before submitting more requests."},
                    headers={"Retry-After": str(retry_after)},
                )

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
            if remaining is not None:
                response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response


def require_api_key(request: Request) -> None:
    """Enforce API-key auth when configured; fail closed in production by default.

    A deliberately public demo must opt in with OCULENS_ALLOW_PUBLIC_DEMO=true.
    That mode is intended only for non-sensitive demonstration data.
    """
    settings = request.app.state.settings
    expected = (getattr(settings, "api_key", "") or "").strip()
    require_configured_key = bool(getattr(settings, "require_api_key_enabled", False))
    allow_public_demo = bool(getattr(settings, "allow_public_demo", False))
    if not expected:
        if require_configured_key and not allow_public_demo:
            raise HTTPException(
                status_code=503,
                detail="Protected API is not configured: set OCULENS_API_KEY or explicitly enable a non-sensitive public demo.",
            )
        return

    provided = request.headers.get("x-api-key", "").strip()
    if not provided:
        auth_header = request.headers.get("authorization", "").strip()
        if auth_header.lower().startswith("bearer "):
            provided = auth_header[7:].strip()

    if not provided or not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: valid X-API-Key or Authorization Bearer token required.",
        )
