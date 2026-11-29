"""Hardened HTTP download service.

Remote fetching is an opt-in capability (see ``SecurityConfig.allow_url_fetch``);
the supported ingestion path is an upload addressed by document ID.  When it is
used, every request goes through the SSRF guard in ``netguard``:

- the URL and its resolved addresses are validated before connecting,
- redirects are **never** followed automatically — each hop is re-validated
  and the hop count is capped,
- the peer address of the established connection is re-checked,
- the body is streamed with a hard size cap,
- connect / read timeouts apply to every request.

Successful downloads are cached in the ``download_cache`` layer.  Transient
errors trigger up to 3 attempts with back-off.
"""

from __future__ import annotations

import asyncio
from urllib.parse import urljoin

import httpx

from mcp_server.core.config import security_config
from mcp_server.core.errors import DownloadError, ValidationError
from mcp_server.core.logging import get_logger
from mcp_server.services.cache import get_cached_download, put_cached_download
from mcp_server.services.netguard import (
    assert_public_peer,
    check_url_syntax,
    validate_public_url,
)

logger = get_logger("downloader")

MAX_RETRIES = 3
RETRY_BACKOFF = [1, 3, 5]  # seconds
_REDIRECT_CODES = {301, 302, 303, 307, 308}

# Module-level async client — reuses TCP connections across downloads.
# Created lazily on first use so the event loop exists.
_client: httpx.AsyncClient | None = None


def _get_client() -> httpx.AsyncClient:
    """Return (or create) the module-level ``httpx.AsyncClient``."""
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(60.0, connect=15.0),
            follow_redirects=False,   # redirects are handled (and re-validated) manually
            trust_env=False,          # ignore ambient proxy env vars
            headers={"User-Agent": "MCP-RAG-Server/2.1"},
            limits=httpx.Limits(
                max_connections=20,
                max_keepalive_connections=10,
            ),
        )
    return _client


async def close_client() -> None:
    """Shut down the shared HTTP client (call during server shutdown)."""
    global _client
    if _client is not None and not _client.is_closed:
        await _client.aclose()
        _client = None


def _safe(url: str) -> str:
    """URL with the query string dropped, for logs (queries can carry tokens)."""
    return url.split("?", 1)[0][:120]


async def _fetch_once(client: httpx.AsyncClient, url: str) -> bytes:
    """One logical GET: validate, follow validated redirects, stream with a cap."""
    limit = security_config.max_fetch_bytes
    current = url

    for _hop in range(security_config.max_redirects + 1):
        await validate_public_url(current)

        async with client.stream("GET", current) as resp:
            stream = resp.extensions.get("network_stream")
            if stream is not None:
                assert_public_peer(stream.get_extra_info("server_addr"))

            if resp.status_code in _REDIRECT_CODES:
                location = resp.headers.get("location")
                if not location:
                    raise DownloadError("Redirect response without a Location header")
                current = urljoin(current, location)
                continue

            resp.raise_for_status()

            declared = resp.headers.get("content-length")
            if declared and declared.isdigit() and int(declared) > limit:
                raise ValidationError(
                    f"Remote file exceeds the {limit // (1024 * 1024)} MB download limit"
                )

            chunks: list[bytes] = []
            total = 0
            async for chunk in resp.aiter_bytes():
                total += len(chunk)
                if total > limit:
                    raise ValidationError(
                        f"Remote file exceeds the {limit // (1024 * 1024)} MB download limit"
                    )
                chunks.append(chunk)
            return b"".join(chunks)

    raise DownloadError(f"Too many redirects (limit {security_config.max_redirects})")


async def download(url: str) -> bytes:
    """Download *url* and return raw bytes (cached after first fetch)."""
    check_url_syntax(url)  # cheap, no I/O — rejects bad schemes / private literals

    cached = get_cached_download(url)
    if cached is not None:
        logger.info("download.cache_hit", extra={"url": _safe(url)})
        return cached

    client = _get_client()
    last_error: Exception | None = None

    for attempt in range(MAX_RETRIES):
        try:
            data = await _fetch_once(client, url)
            put_cached_download(url, data)
            logger.info(
                "download.success",
                extra={"url": _safe(url), "bytes": len(data), "attempt": attempt + 1},
            )
            return data

        except ValidationError:
            raise  # policy violation — never retried

        except httpx.HTTPStatusError as exc:
            # 4xx errors are client errors — no point retrying.
            if exc.response.status_code < 500:
                raise DownloadError(
                    f"HTTP {exc.response.status_code} while fetching the document"
                ) from exc
            last_error = exc

        except DownloadError as exc:
            # DNS failure or redirect problem: retry DNS failures, not the rest.
            if "resolve" not in str(exc).lower():
                raise
            last_error = exc

        except (httpx.RequestError, httpx.TimeoutException) as exc:
            last_error = exc

        if attempt < MAX_RETRIES - 1:
            wait = RETRY_BACKOFF[attempt]
            logger.warning(
                "download.retry",
                extra={"url": _safe(url), "attempt": attempt + 1, "wait": wait},
            )
            await asyncio.sleep(wait)

    raise DownloadError(
        f"Failed to download the document after {MAX_RETRIES} attempts: "
        f"{type(last_error).__name__}"
    )
