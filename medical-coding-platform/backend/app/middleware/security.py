"""
Security middleware for API key authentication and rate limiting.
"""
import time
import hmac
from collections import defaultdict
from typing import Dict, Tuple

from fastapi import Request, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from loguru import logger

from app.config import settings


# Paths that don't require authentication
PUBLIC_PATHS = {"/", "/health", "/docs", "/redoc", "/openapi.json"}


class APIKeyMiddleware(BaseHTTPMiddleware):
    """
    Validates API key from X-API-Key header on protected endpoints.
    Skips authentication for health/docs endpoints.
    """

    async def dispatch(self, request: Request, call_next):
        if not settings.api_key_enabled:
            return await call_next(request)

        # Allow public paths without auth
        if request.url.path in PUBLIC_PATHS:
            return await call_next(request)

        api_key = request.headers.get("X-API-Key")
        if not api_key:
            logger.warning(f"Missing API key for {request.url.path}")
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={
                    "error": "Unauthorized",
                    "message": "Missing X-API-Key header",
                },
            )

        # Constant-time comparison to prevent timing attacks
        valid = any(
            hmac.compare_digest(api_key, valid_key)
            for valid_key in settings.api_keys_list
        )
        if not valid:
            logger.warning(f"Invalid API key for {request.url.path}")
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={
                    "error": "Forbidden",
                    "message": "Invalid API key",
                },
            )

        return await call_next(request)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Simple sliding-window rate limiter based on client IP.
    """

    def __init__(self, app, max_requests: int = 100, window_seconds: int = 60):
        super().__init__(app)
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        # client_ip -> list of timestamps
        self._request_log: Dict[str, list] = defaultdict(list)

    def _get_client_ip(self, request: Request) -> str:
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            return forwarded.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    def _is_rate_limited(self, client_ip: str) -> Tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds

        # Prune old entries
        timestamps = self._request_log[client_ip]
        self._request_log[client_ip] = [t for t in timestamps if t > cutoff]
        timestamps = self._request_log[client_ip]

        if len(timestamps) >= self.max_requests:
            return True, 0

        timestamps.append(now)
        return False, self.max_requests - len(timestamps)

    async def dispatch(self, request: Request, call_next):
        # Skip rate limiting for health/docs
        if request.url.path in PUBLIC_PATHS:
            return await call_next(request)

        client_ip = self._get_client_ip(request)
        limited, remaining = self._is_rate_limited(client_ip)

        if limited:
            logger.warning(f"Rate limit exceeded for {client_ip}")
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "error": "Too Many Requests",
                    "message": f"Rate limit exceeded. Max {self.max_requests} requests per {self.window_seconds}s.",
                },
                headers={"Retry-After": str(self.window_seconds)},
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-RateLimit-Limit"] = str(self.max_requests)
        return response
