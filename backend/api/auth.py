"""API authentication for the Guarded AI Agent backend.

Every ``/api`` router except the health probe depends on
``require_principal``.  Callers authenticate with an API key sent as
``X-API-Key: <key>`` (or ``Authorization: Bearer <key>``).  Each key maps to a
**tenant**; the resulting ``Principal`` is what scopes conversations and
documents.

Configuration (see ``.env.example``):

    BACKEND_API_KEY=<key>                     one key, tenant "default"
    BACKEND_API_KEYS=acme:<key>,globex:<key>  several tenants

Fail-closed behaviour: if no key is configured, protected routes return 503
rather than running open.  The only way to run without authentication is to
set ``BACKEND_AUTH_DISABLED=true`` explicitly, which is intended for local
development on loopback and is logged loudly at startup.
"""

from __future__ import annotations

import hmac
import logging
from dataclasses import dataclass

from fastapi import HTTPException, Request, status

from backend.core.config import get_settings

logger = logging.getLogger(__name__)

DEFAULT_TENANT = "default"


@dataclass(frozen=True)
class Principal:
    """The authenticated caller."""
    tenant_id: str
    authenticated: bool = True

    def context(self) -> dict[str, str]:
        """Trusted, server-side context handed to the tool loop."""
        return {"tenant_id": self.tenant_id}


def _extract_key(request: Request) -> str:
    key = request.headers.get("x-api-key", "").strip()
    if key:
        return key
    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer":
        return value.strip()
    return ""


def _match(supplied: str, keys: dict[str, str]) -> str | None:
    """Constant-time lookup: every configured key is compared, no early exit."""
    matched: str | None = None
    supplied_bytes = supplied.encode()
    for key, tenant in keys.items():
        if hmac.compare_digest(supplied_bytes, key.encode()):
            matched = tenant
    return matched


async def require_principal(request: Request) -> Principal:
    settings = get_settings()

    if settings.auth_disabled:
        return Principal(tenant_id=DEFAULT_TENANT, authenticated=False)

    if not settings.auth_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "API authentication is not configured. Set BACKEND_API_KEY (or "
                "BACKEND_API_KEYS) in the project .env file."
            ),
        )

    supplied = _extract_key(request)
    tenant = _match(supplied, settings.api_keys) if supplied else None
    if tenant is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return Principal(tenant_id=tenant)


def log_auth_mode() -> None:
    settings = get_settings()
    if settings.auth_disabled:
        logger.warning(
            "API AUTHENTICATION IS DISABLED (BACKEND_AUTH_DISABLED=true). Every request "
            "is treated as tenant '%s'. Do not expose this server beyond localhost.",
            DEFAULT_TENANT,
        )
    elif not settings.auth_configured:
        logger.error(
            "No API key configured: protected routes will return 503 until "
            "BACKEND_API_KEY / BACKEND_API_KEYS is set."
        )
    else:
        logger.info(
            "API authentication enabled: %d key(s) across %d tenant(s).",
            len(settings.api_keys), len(set(settings.api_keys.values())),
        )
