"""SSRF guard for outbound document fetches.

Used only when remote URL fetching is explicitly enabled
(``DOCRAG_ALLOW_URL_FETCH=true``).  The checks, in order:

1. Scheme must be http or https; no embedded credentials.
2. Optional host allow-list (``DOCRAG_URL_ALLOWED_HOSTS``).
3. Known cloud-metadata hostnames are rejected outright.
4. The hostname is resolved and **every** returned address must be a public,
   globally routable unicast address — loopback, RFC1918 private ranges,
   link-local (incl. 169.254.169.254), CGNAT, multicast, reserved, and
   unspecified addresses are all rejected, as are IPv4-mapped IPv6 forms of
   the same.
5. The downloader never auto-follows redirects; each hop is re-validated here.
6. After connecting, the downloader re-checks the peer address actually used
   (see ``assert_public_peer``) to narrow the DNS-rebinding window.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from urllib.parse import urlsplit

from mcp_server.core.config import security_config
from mcp_server.core.errors import DownloadError, ValidationError

_METADATA_HOSTS = frozenset({
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
    "instance-data",
    "instance-data.ec2.internal",
    "metadata.azure.com",
    "metadata.azure.internal",
})

_BLOCKED_SUFFIXES = (".localhost", ".local", ".internal", ".lan", ".home.arpa")

# Carrier-grade NAT; ``ipaddress`` does not flag it as private on every Python.
_EXTRA_BLOCKED_NETS = (
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("192.0.0.0/24"),
    ipaddress.ip_network("198.18.0.0/15"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("64:ff9b::/96"),   # NAT64 — can embed private IPv4
)


def is_public_ip(value: str) -> bool:
    """True only for globally routable unicast addresses."""
    try:
        ip = ipaddress.ip_address(value.split("%", 1)[0])
    except ValueError:
        return False

    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return is_public_ip(str(ip.ipv4_mapped))
        if ip.sixtofour is not None:
            return is_public_ip(str(ip.sixtofour))

    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or getattr(ip, "is_site_local", False)
    ):
        return False
    if any(ip in net for net in _EXTRA_BLOCKED_NETS if net.version == ip.version):
        return False
    return bool(getattr(ip, "is_global", True))


def check_url_syntax(url: str) -> tuple[str, str, int]:
    """Cheap, I/O-free validation.  Returns ``(scheme, host, port)``."""
    if not isinstance(url, str) or not url:
        raise ValidationError("URL must be a non-empty string")
    if len(url) > security_config.max_url_length:
        raise ValidationError(f"URL exceeds maximum length of {security_config.max_url_length}")

    parts = urlsplit(url)
    scheme = (parts.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise ValidationError("Only http:// and https:// URLs are supported")
    if parts.username or parts.password:
        raise ValidationError("URLs containing credentials are not allowed")

    host = (parts.hostname or "").strip().rstrip(".").lower()
    if not host:
        raise ValidationError("URL has no host")
    try:
        port = parts.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise ValidationError("URL has an invalid port") from exc

    if host == "localhost" or host in _METADATA_HOSTS or host.endswith(_BLOCKED_SUFFIXES):
        raise ValidationError("URL host is not allowed")

    allowed = security_config.url_allowed_hosts
    if allowed and not any(host == a or host.endswith("." + a) for a in allowed):
        raise ValidationError("URL host is not in the configured allow-list")

    # Literal IPs are judged immediately, without DNS.
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if not is_public_ip(host):
            raise ValidationError("URL resolves to a non-public address, which is not allowed")

    return scheme, host, port


async def validate_public_url(url: str) -> None:
    """Full validation including DNS resolution.  Raises on any violation."""
    _, host, port = check_url_syntax(url)

    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise DownloadError(f"Could not resolve host '{host}'") from exc

    addresses = {info[4][0] for info in infos}
    if not addresses:
        raise DownloadError(f"Could not resolve host '{host}'")
    if not all(is_public_ip(addr) for addr in addresses):
        raise ValidationError("URL resolves to a non-public address, which is not allowed")


def assert_public_peer(peer: object) -> None:
    """Verify the address the socket actually connected to."""
    if not peer:
        return  # transport did not expose it; pre-connect validation still applied
    addr = peer[0] if isinstance(peer, (tuple, list)) else str(peer)
    if not is_public_ip(str(addr)):
        raise ValidationError("Connection was made to a non-public address, which is not allowed")
