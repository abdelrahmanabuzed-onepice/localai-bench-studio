"""Secret, credential, URL userinfo, and public IP redaction utilities."""

from __future__ import annotations

import ipaddress
import logging
import re
from typing import Any, Match
from urllib.parse import urlsplit, urlunsplit

REDACTED_IP = "[REDACTED-IP]"
REDACTED_SECRET = "[REDACTED-SECRET]"
REDACTED_USER = "[REDACTED-USER]"

_PRIVATE_V4_NETS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("0.0.0.0/8"),
)

_PRIVATE_V6_NETS = (
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("fc00::/7"),
)

_SENSITIVE_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "access_token",
        "auth_token",
        "authorization",
        "bearer",
        "password",
        "passwd",
        "pwd",
        "secret",
        "secret_key",
        "token",
        "x-api-key",
    }
)

# URL userinfo: scheme://user:pass@host or scheme://user@host
_URL_USERINFO_RE = re.compile(
    r"(?P<scheme>[a-zA-Z][a-zA-Z0-9+.-]*://)"
    r"(?P<user>[^/\s:@]+)"
    r"(?::(?P<password>[^/\s@]*))?"
    r"@",
)

# Bearer / Basic auth headers
_AUTH_HEADER_RE = re.compile(
    r"(?i)\b(authorization\s*:\s*(?:bearer|basic|token)\s+|bearer\s+)([^\s,;\"']+)"
)

# Common token formats
_TOKEN_PREFIX_RE = re.compile(
    r"\b(?:sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{12,}"
    r"|hf_[A-Za-z0-9]{12,}"
    r"|gh[pousr]_[A-Za-z0-9]{12,}"
    r"|AIza[0-9A-Za-z_-]{16,}"
    r"|xox[baprs]-[0-9A-Za-z-]{10,})\b"
)

# Key=value or "key": "value" patterns
_KV_SECRET_RE = re.compile(
    r"(?i)(?P<prefix>(?:api[_-]?key|token|secret(?:_key)?|password|passwd|pwd|auth(?:_token)?)"
    r"\s*(?:=|:)\s*[\"']?)"
    r"(?P<val>[^\s,\"'&;\}\]]+)"
)

# IPv4 candidate (4 octets 0-255, not part of a longer dotted number)
_IPV4_RE = re.compile(
    r"(?<![\d.])"
    r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"
    r"(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}"
    r"(?![\d.])"
)

# IPv6 candidate (bracketed or standalone with at least two colons)
_IPV6_RE = re.compile(
    r"(?<![A-Fa-f0-9:])"
    r"(?:[A-Fa-f0-9]{0,4}:){2,7}[A-Fa-f0-9]{0,4}"
    r"(?![A-Fa-f0-9:])"
)


def is_public_ip(ip_str: str) -> bool:
    """Return True if *ip_str* is a valid non-local / public IP address."""
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False

    if isinstance(addr, ipaddress.IPv4Address):
        return not any(addr in net for net in _PRIVATE_V4_NETS)

    if addr.ipv4_mapped is not None:
        return not any(addr.ipv4_mapped in net for net in _PRIVATE_V4_NETS)

    return not any(addr in net for net in _PRIVATE_V6_NETS)


def _replace_url_userinfo(match: Match[str]) -> str:
    scheme = match.group("scheme")
    has_pw = match.group("password") is not None
    if has_pw:
        return f"{scheme}{REDACTED_USER}:{REDACTED_SECRET}@"
    return f"{scheme}{REDACTED_USER}@"


def _replace_ipv4(match: Match[str]) -> str:
    candidate = match.group(0)
    if is_public_ip(candidate):
        return REDACTED_IP
    return candidate


def _replace_ipv6(match: Match[str]) -> str:
    candidate = match.group(0)
    if "::" not in candidate and candidate.count(":") < 3:
        return candidate
    if is_public_ip(candidate):
        return REDACTED_IP
    return candidate


def redact_text(text: str) -> str:
    """Scrub secrets, API keys, URL userinfo, and public IPs from text."""
    if not text:
        return text
    cleaned = _URL_USERINFO_RE.sub(_replace_url_userinfo, text)
    cleaned = _AUTH_HEADER_RE.sub(rf"\g<1>{REDACTED_SECRET}", cleaned)
    cleaned = _TOKEN_PREFIX_RE.sub(REDACTED_SECRET, cleaned)
    cleaned = _KV_SECRET_RE.sub(rf"\g<prefix>{REDACTED_SECRET}", cleaned)
    cleaned = _IPV4_RE.sub(_replace_ipv4, cleaned)
    cleaned = _IPV6_RE.sub(_replace_ipv6, cleaned)
    return cleaned


def sanitize_url(url: str) -> str:
    """Strip userinfo credentials and redact any public IP host in a URL."""
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
        if parts.scheme and parts.netloc:
            hostname = parts.hostname or ""
            port = parts.port
            if hostname and is_public_ip(hostname):
                host_repr = REDACTED_IP
            elif ":" in hostname and not hostname.startswith("["):
                host_repr = f"[{hostname}]"
            else:
                host_repr = hostname
            netloc = f"{host_repr}:{port}" if port is not None else host_repr
            cleaned = urlunsplit((parts.scheme, netloc, parts.path, "", ""))
            return redact_text(cleaned)
    except ValueError:
        pass
    return redact_text(raw)


def sanitize_data(value: Any) -> Any:
    """Recursively scrub secrets and public IPs from arbitrary JSON-like structures."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        sanitized = {}
        for k, v in value.items():
            key_str = str(k)
            if key_str.lower() in _SENSITIVE_KEYS and v not in (None, ""):
                sanitized[k] = REDACTED_SECRET
            else:
                sanitized[k] = sanitize_data(v)
        return sanitized
    if isinstance(value, list):
        return [sanitize_data(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_data(item) for item in value]
    return value


class SafeRedactFilter(logging.Filter):
    """Logging filter that scrubs credentials and public IPs from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            record.msg = redact_text(msg)
            record.args = ()
        except Exception:
            record.msg = redact_text(str(record.msg))
            record.args = ()
        return True
