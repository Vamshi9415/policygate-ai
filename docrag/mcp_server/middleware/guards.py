"""Security guards: rate limiting and input validation.

These are pure functions (no I/O) so they can be called synchronously
inside the ``guarded`` decorator without awaiting anything.
"""

from __future__ import annotations

import re
import time
import threading

from mcp_server.core.config import security_config
from mcp_server.core.errors import RateLimitError, ValidationError
from mcp_server.core.logging import get_logger

logger = get_logger("guards")

# ═══════════════════════════════════════════════════════════════════
# Rate Limiting — per-user token-bucket algorithm
# ═══════════════════════════════════════════════════════════════════

class _TokenBucket:
    """Thread-safe token-bucket rate limiter."""

    def __init__(self, rpm: int):
        self.capacity = float(rpm)
        self.tokens = float(rpm)
        self.refill_rate = rpm / 60.0  # tokens per second
        self.last_refill = time.monotonic()
        self._lock = threading.Lock()

    def consume(self) -> bool:
        with self._lock:
            now = time.monotonic()
            self.tokens = min(
                self.capacity,
                self.tokens + (now - self.last_refill) * self.refill_rate,
            )
            self.last_refill = now
            if self.tokens >= 1.0:
                self.tokens -= 1.0
                return True
            return False


# Per-user buckets keyed by API key (or "anonymous" when auth is off).
# A global bucket is kept as a fallback / total-server cap.
_user_buckets: dict[str, _TokenBucket] = {}
_user_buckets_lock = threading.Lock()
_global_bucket = _TokenBucket(security_config.rate_limit_rpm * 5)  # 5× headroom

# Maximum number of tracked users to prevent memory leak from key enumeration
_MAX_USER_BUCKETS = 1000


def _get_user_bucket(api_key: str) -> _TokenBucket:
    """Return (or create) a per-user token bucket."""
    with _user_buckets_lock:
        bucket = _user_buckets.get(api_key)
        if bucket is not None:
            return bucket
        # Evict oldest bucket if at capacity (simple FIFO eviction)
        if len(_user_buckets) >= _MAX_USER_BUCKETS:
            oldest_key = next(iter(_user_buckets))
            del _user_buckets[oldest_key]
        bucket = _TokenBucket(security_config.rate_limit_rpm)
        _user_buckets[api_key] = bucket
        return bucket


def check_rate_limit(tool_name: str = "", api_key: str = "", *, client_id: str = "") -> None:
    """Consume one token from the per-client and global buckets.

    Rate limiting is **not** authentication.  Callers are authenticated at the
    transport layer (bearer token, see ``middleware.http``); this function only
    meters usage.

    Rate-limits are enforced at **two levels**:
    - **Per-client**: each client identity (the tenant the authenticated
      caller is acting for) gets its own bucket at ``rate_limit_rpm``
      requests per minute.  Calls with no identity share one bucket.
    - **Global**: A server-wide bucket at 5× the per-client rate prevents
      the total load from exceeding hardware capacity.

    Parameters
    ----------
    tool_name:
        Name of the tool being invoked (for logging).
    client_id:
        Identity to meter against (tenant id).
    api_key:
        Deprecated alias for ``client_id``, kept for backwards compatibility.
    """
    user_key = client_id or api_key or "anonymous"
    user_bucket = _get_user_bucket(user_key)

    if not user_bucket.consume():
        logger.warning(
            "rate_limit.per_client",
            extra={"detail": f"client={user_key[:16]} exceeded {security_config.rate_limit_rpm} rpm"},
        )
        raise RateLimitError(
            f"Rate limit exceeded ({security_config.rate_limit_rpm} req/min). "
            f"Try again shortly."
        )

    if not _global_bucket.consume():
        # Refund the user token since the request won't proceed
        with user_bucket._lock:
            user_bucket.tokens = min(user_bucket.capacity, user_bucket.tokens + 1.0)
        logger.warning(
            "rate_limit.global",
            extra={"detail": "global server rate limit exceeded"},
        )
        raise RateLimitError(
            "Server is under heavy load. Try again shortly."
        )


# ═══════════════════════════════════════════════════════════════════
# Input Validation
# ═══════════════════════════════════════════════════════════════════

_SAFE_URL_RE = re.compile(
    r"^https?://"
    r"[a-zA-Z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+"
    r"$"
)


def validate_url(url: str) -> None:
    """Raise ``ValidationError`` if *url* is missing, oversized, or malformed."""
    if not url or not isinstance(url, str):
        raise ValidationError("URL must be a non-empty string")
    if len(url) > security_config.max_url_length:
        raise ValidationError(
            f"URL exceeds maximum length of {security_config.max_url_length}"
        )
    if not _SAFE_URL_RE.match(url):
        raise ValidationError(
            "URL must start with http:// or https:// and contain only valid characters"
        )


def validate_text(text: str, field_name: str = "text") -> None:
    """Raise ``ValidationError`` if *text* is not a string or too long."""
    if not isinstance(text, str):
        raise ValidationError(f"{field_name} must be a string")
    if len(text) > security_config.max_text_length:
        raise ValidationError(
            f"{field_name} exceeds maximum length of {security_config.max_text_length:,} characters"
        )


# ``MCPRouter`` (health/info routes, bearer-token auth, upload API) lives in
# ``mcp_server.middleware.http``; re-exported here for backwards compatibility.
from mcp_server.middleware.http import MCPRouter  # noqa: E402, F401
