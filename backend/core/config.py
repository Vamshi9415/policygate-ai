"""Central configuration for the Guarded AI Agent backend.

One ``.env`` at the project root is the single source of configuration for
every service.  It is located from this file's path — never from the current
working directory — so ``uvicorn backend.app:app`` behaves the same no matter
where it is launched from.  Real environment variables always win over the
file.

Nothing in this module logs or exposes a secret value.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(ENV_FILE, override=False)


def _bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def _csv(name: str) -> tuple[str, ...]:
    return tuple(p.strip() for p in os.getenv(name, "").split(",") if p.strip())


@dataclass(frozen=True)
class Settings:
    # ── DocRAG MCP provider ────────────────────────────────────────
    docrag_enabled: bool
    docrag_required: bool
    docrag_mcp_url: str
    docrag_mcp_token: str
    docrag_connect_retries: int
    docrag_connect_retry_delay: float
    docrag_tool_timeout: float

    # ── MCP (all providers) ────────────────────────────────────────
    mcp_tool_timeout: float
    mcp_connect_timeout: float
    context7_api_key: str
    running_on_vercel: bool

    # ── API authentication ─────────────────────────────────────────
    api_keys: dict[str, str]          # api key -> tenant id
    auth_disabled: bool

    # ── Uploads ────────────────────────────────────────────────────
    max_upload_bytes: int

    # ── Misc ───────────────────────────────────────────────────────
    cors_extra_origins: tuple[str, ...]
    seed_default_policies: bool
    approval_poll_interval: float
    # How often stale PENDING approvals are timed out (seconds).  0 disables
    # the periodic sweep; the one-off startup sweep still runs.
    approval_sweep_interval: float = 30.0

    @property
    def docrag_base_url(self) -> str:
        """Origin of the DocRAG service (the MCP URL without its path)."""
        parts = urlsplit(self.docrag_mcp_url)
        return f"{parts.scheme}://{parts.netloc}"

    @property
    def auth_configured(self) -> bool:
        return bool(self.api_keys)


def _load_api_keys() -> dict[str, str]:
    """``BACKEND_API_KEYS=tenantA:key1,tenantB:key2`` and/or ``BACKEND_API_KEY``.

    A bare ``BACKEND_API_KEY`` maps to the tenant ``default``.
    """
    keys: dict[str, str] = {}
    for item in _csv("BACKEND_API_KEYS"):
        tenant, sep, key = item.partition(":")
        tenant, key = tenant.strip(), key.strip()
        if sep and tenant and key:
            keys[key] = tenant
    single = os.getenv("BACKEND_API_KEY", "").strip()
    if single:
        keys.setdefault(single, "default")
    return keys


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        docrag_enabled=_bool("DOCRAG_ENABLED", True),
        docrag_required=_bool("DOCRAG_REQUIRED", True),
        docrag_mcp_url=os.getenv("DOCRAG_MCP_URL", "").strip() or "http://127.0.0.1:8001/mcp",
        docrag_mcp_token=os.getenv("DOCRAG_MCP_TOKEN", "").strip(),
        docrag_connect_retries=_int("DOCRAG_CONNECT_RETRIES", 5),
        docrag_connect_retry_delay=_float("DOCRAG_CONNECT_RETRY_DELAY", 3.0),
        docrag_tool_timeout=_float("DOCRAG_TOOL_TIMEOUT_SECONDS", 600.0),
        mcp_tool_timeout=_float("MCP_TOOL_TIMEOUT_SECONDS", 120.0),
        mcp_connect_timeout=_float("MCP_CONNECT_TIMEOUT_SECONDS", 30.0),
        context7_api_key=os.getenv("CONTEXT7_API_KEY", "").strip(),
        running_on_vercel=bool(os.getenv("VERCEL")),
        api_keys=_load_api_keys(),
        auth_disabled=_bool("BACKEND_AUTH_DISABLED", False),
        max_upload_bytes=_int("MAX_UPLOAD_MB", 25) * 1024 * 1024,
        cors_extra_origins=_csv("CORS_ALLOW_ORIGINS"),
        seed_default_policies=_bool("SEED_DEFAULT_POLICIES", True),
        approval_poll_interval=_float("APPROVAL_POLL_INTERVAL_SECONDS", 2.0),
        approval_sweep_interval=_float("APPROVAL_SWEEP_INTERVAL_SECONDS", 30.0),
    )
