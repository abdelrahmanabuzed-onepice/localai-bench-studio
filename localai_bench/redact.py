"""Secret, credential, URL userinfo, and public IP redaction utilities."""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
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
        "access-token",
        "auth_token",
        "auth-token",
        "authorization",
        "bearer",
        "client_secret",
        "client-secret",
        "password",
        "passwd",
        "private_key",
        "private-key",
        "pwd",
        "refresh_token",
        "refresh-token",
        "secret",
        "secret_key",
        "secret-key",
        "token",
        "x-api-key",
        "x-goog-api-key",
    }
)

# URL userinfo: scheme://user:pass@host, scheme://user@host, or scheme://:pass@host
_URL_USERINFO_RE = re.compile(
    r"(?P<scheme>[a-zA-Z][a-zA-Z0-9+.-]*://)"
    r"(?:(?P<user>[^/\s:@]+)(?::(?P<password>[^/\s@]*))?|:(?P<password_only>[^/\s@]+))"
    r"@",
)

# Proxy-Authorization / Authorization / Bearer / prose-safe Basic & Token headers
_AUTH_HEADER_RE = re.compile(
    r"(?i)"
    r"("
    r"(?:proxy-)?authorization[\"']?\s*:\s*[\"']?(?:(?:bearer|basic|token)\s+)?"
    r"|"
    r"\bbearer\s+"
    r"|"
    r"\b(?:basic|token)\s+(?=(?-i:[A-Za-z0-9._\-~+/=]*(?:[\d_\-~+/=]|[a-z][A-Z]|[A-Z]{2,}[a-z0-9])|[A-Za-z0-9]{12,}))"
    r")"
    r"(?!(?:bearer|basic|token)\s+\[REDACTED\b|\[REDACTED\b)"
    r"([^\s,;\"']+)"
)

# Common token formats
_TOKEN_PREFIX_RE = re.compile(
    r"\b(?:sk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_-]{12,}"
    r"|gsk_[A-Za-z0-9_-]{12,}"
    r"|pplx-[A-Za-z0-9_-]{12,}"
    r"|nvapi-[A-Za-z0-9_-]{12,}"
    r"|csk-[A-Za-z0-9_-]{12,}"
    r"|AQ\.[A-Za-z0-9_-]{12,}"
    r"|SG\.[A-Za-z0-9._-]{12,}"
    r"|hf_[A-Za-z0-9_-]{12,}"
    r"|github_pat_[A-Za-z0-9_]{12,}"
    r"|gh[pousr]_[A-Za-z0-9_]{12,}"
    r"|AIza[0-9A-Za-z_-]{16,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|xox[baprs]-[0-9A-Za-z-]{10,})\b"
)
_WIN_USER_PATH_RE = re.compile(
    r"([A-Za-z]:[\\/]+Users[\\/]+)(?!(?:Public|Default(?:\s+User)?|All Users|<USER>|\[REDACTED-USER\])(?:[\\/;>\"']|$))([^\\/:*?\"<>|\r\n';]+)",
    re.IGNORECASE,
)
_LINUX_HOME_PATH_RE = re.compile(
    r"(/home/)(?!(?:<USER>|linuxbrew|\[REDACTED-USER\])(?:/|;|>|$))([^/\s\\:*?\"<>|\r\n';]+)"
)

# Key=value, --flag=value, --flag value, or "key": "value" patterns
_KV_SECRET_RE = re.compile(
    r"(?i)(?P<prefix>"
    r"--(?:x-goog-api-key|x-api-key|apikey|api[_-]?key|client[_-]?secret|access[_-]?token|refresh[_-]?token|private[_-]?key|token|secret(?:[_-]?key)?|password|passwd|pwd|auth(?:[_-]?token)?)"
    r"(?:[\"']?\s*(?:=|:)\s*[\"']?|\s+(?![\"']?\[REDACTED\b))"
    r"|\b(?:x-goog-api-key|x-api-key|apikey|api[_-]?key|client[_-]?secret|access[_-]?token|refresh[_-]?token|private[_-]?key|token|secret(?:[_-]?key)?|password|passwd|pwd|auth(?:[_-]?token)?)"
    r"[\"']?\s*(?:=|:)\s*[\"']?)"
    r"(?!\[REDACTED)(?P<val>[^\s,\"'&;\}\]]+)"
)

# IPv4 candidate (4 octets 0-255, not part of a longer dotted number)
_IPV4_RE = re.compile(
    r"(?<![\d.])"
    r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"
    r"(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}"
    r"(?![\d.])"
)

# IPv6 candidate (standalone or bracketed, avoiding alphanumeric word substrings like ollama::llama)
_IPV6_RE = re.compile(
    r"(?<![A-Za-z0-9_:])"
    r"(?:[A-Fa-f0-9]{0,4}:){2,7}[A-Fa-f0-9]{0,4}"
    r"(?![A-Za-z0-9_:])"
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
    if match.group("password_only") is not None:
        return f"{scheme}:{REDACTED_SECRET}@"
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
    cleaned = _WIN_USER_PATH_RE.sub(rf"\1{REDACTED_USER}", cleaned)
    cleaned = _LINUX_HOME_PATH_RE.sub(rf"\1{REDACTED_USER}", cleaned)
    cleaned = _IPV4_RE.sub(_replace_ipv4, cleaned)
    cleaned = _IPV6_RE.sub(_replace_ipv6, cleaned)
    return cleaned


_METADATA_HOSTS = frozenset({"metadata.google.internal", "metadata.goog", "instance-data", "metadata", "169.254.169.254", "100.100.100.200", "fd00:ec2::254"})
_METADATA_IPS = frozenset({"169.254.169.254", "169.254.170.2", "100.100.100.200", "fd00:ec2::254"})
_LINK_LOCAL_NETS = (
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("fe80::/10"),
)


def _is_blocked_endpoint_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    check_addr = addr.ipv4_mapped if (isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None) else addr
    return (
        any(check_addr in net for net in _LINK_LOCAL_NETS)
        or str(check_addr) in _METADATA_IPS
        or check_addr.is_unspecified
        or check_addr.is_multicast
    )


def validate_endpoint_url(base_url: str) -> str:
    """Validate HTTP(S) inference endpoint URL and block cloud metadata, unspecified, multicast, CRLF/NUL, and DNS-rebinding SSRF targets."""
    raw = base_url or ""
    low_raw = raw.lower()
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw) or "%0d" in low_raw or "%0a" in low_raw or "%00" in low_raw:
        raise ValueError("Endpoint URL contains invalid control characters")
    cleaned = raw.strip().rstrip("/")
    if not cleaned:
        raise ValueError("Endpoint URL must not be empty")
    try:
        parsed = urlsplit(cleaned)
    except ValueError as exc:
        raise ValueError(f"Malformed HTTP(S) endpoint URL: {sanitize_url(cleaned)}") from exc
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid HTTP(S) endpoint URL: {sanitize_url(cleaned)}")
    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname or hostname in _METADATA_HOSTS or hostname.endswith((".internal", ".onion", ".localdomain", ".home.arpa", ".lan", ".arpa", ".invalid")):
        raise ValueError(f"Endpoint host rejected by metadata SSRF guard: {sanitize_url(cleaned)}")
    try:
        addr = ipaddress.ip_address(hostname.split("%", 1)[0])
        if _is_blocked_endpoint_ip(addr):
            raise ValueError(f"Endpoint IP rejected by link-local/metadata SSRF guard: {sanitize_url(cleaned)}")
        return cleaned
    except ValueError as exc:
        if "SSRF guard" in str(exc):
            raise

    if hostname != "localhost":
        try:
            infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
        except OSError:
            infos = []
        for info in infos:
            raw_addr = str(info[4][0]).split("%", 1)[0]
            try:
                resolved = ipaddress.ip_address(raw_addr)
            except ValueError:
                continue
            if _is_blocked_endpoint_ip(resolved):
                raise ValueError(f"Resolved endpoint IP rejected by link-local/metadata SSRF guard: {sanitize_url(cleaned)}")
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
            if isinstance(record.msg, str):
                record.msg = redact_text(record.msg)
            else:
                record.msg = redact_text(str(record.msg))

            if isinstance(record.args, tuple):
                record.args = tuple(sanitize_data(arg) for arg in record.args)
            elif isinstance(record.args, dict):
                record.args = sanitize_data(record.args)
        except Exception:
            record.msg = redact_text(str(record.msg))
        return True


def install_redact_logging() -> None:
    """Attach SafeRedactFilter to root/package/uvicorn loggers and all their handlers."""
    logger_names = {
        "",
        "localai_bench",
        "localai_bench.clients",
        "localai_bench.server",
        "localai_bench.benchmark",
        "httpx",
        "httpcore",
        "uvicorn",
        "uvicorn.error",
        "uvicorn.access",
    }
    for existing_name in list(logging.Logger.manager.loggerDict.keys()):
        if existing_name.startswith(("localai_bench", "uvicorn", "httpx")):
            logger_names.add(existing_name)

    for name in logger_names:
        target_logger = logging.getLogger(name) if name else logging.getLogger()
        if not any(isinstance(f, SafeRedactFilter) for f in target_logger.filters):
            target_logger.addFilter(SafeRedactFilter())
        for handler in target_logger.handlers:
            if not any(isinstance(f, SafeRedactFilter) for f in handler.filters):
                handler.addFilter(SafeRedactFilter())
