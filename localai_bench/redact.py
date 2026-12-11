"""Secret, credential, URL userinfo, and public IP redaction utilities."""

from __future__ import annotations

import ipaddress
import logging
import os
from pathlib import Path
import re
import socket
import stat
import tempfile
from typing import Any, Match, Optional, Union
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
        "csrf_token",
        "csrf-token",
        "csrftoken",
        "db_password",
        "db-password",
        "id_token",
        "id-token",
        "password",
        "passwd",
        "private_key",
        "private-key",
        "proxy_password",
        "proxy-password",
        "pwd",
        "refresh_token",
        "refresh-token",
        "secret",
        "secret_key",
        "secret-key",
        "session_token",
        "session-token",
        "smtp_pass",
        "smtp_password",
        "token",
        "x-api-key",
        "x-auth-token",
        "x-csrf-token",
        "x-goog-api-key",
        "x-xsrf-token",
        "x_xsrf_token",
        "xsrf-token",
        "xsrf_token",
    }
)

# URL userinfo: scheme://user:pass@host, scheme://user@host, or scheme://:pass@host (stop before ?/#)
_URL_USERINFO_RE = re.compile(
    r"(?P<scheme>[a-zA-Z][a-zA-Z0-9+.-]*://)"
    r"(?:(?P<user>[^/\s:@?#]+)(?::(?P<password>[^/\s@?#]*))?|:(?P<password_only>[^/\s@?#]+))"
    r"@",
)
_NONNUMERIC_PORT_USERINFO_RE = re.compile(
    r"(nonnumeric port:\s*'?)((?!\[REDACTED\b)[^/'\"@\s]+@)",
    re.IGNORECASE,
)

# Proxy-Authorization / Authorization / Bearer / prose-safe Basic & Token headers
_AUTH_HEADER_RE = re.compile(
    r"(?i)"
    r"("
    r"(?:proxy-)?authorization[\"']?\s*:\s*[\"']?(?:(?:bearer|basic|token|apikey|api-key)\s+)?"
    r"|"
    r"(?<!-)\bbearer\s+"
    r"|"
    r"(?<=-)\bbearer\s+(?=(?-i:[A-Za-z0-9._~+/=]*(?:[\d_~+/=]|[a-z][A-Z]|[A-Z]{2,}[a-z0-9])|[A-Za-z0-9]{12,}))"
    r"|"
    r"(?<!-)\b(?:basic|token|apikey|api-key)\s+(?=(?-i:[A-Za-z0-9._\-~+/=]*(?:[\d_~+/=]|[a-z][A-Z]|[A-Z]{2,}[a-z0-9])|[A-Za-z0-9]{12,}))"
    r")"
    r"(?!(?:bearer|basic|token|apikey|api-key)\s+\[REDACTED\b|\[REDACTED\b)"
    r"([^\s,;\"'\}\])]+)"
)

# Common token formats
_TOKEN_PREFIX_RE = re.compile(
    r"\b(?:sk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_-]{12,}"
    r"|gsk_[A-Za-z0-9_-]{12,}"
    r"|pplx-[A-Za-z0-9_-]{12,}"
    r"|nvapi-[A-Za-z0-9_-]{12,}"
    r"|csk-[A-Za-z0-9_-]{12,}"
    r"|AQ\.[A-Za-z0-9_-]{12,}"
    r"|SG\.(?:[A-Za-z0-9_-]{12,}(?:\.[A-Za-z0-9_-]{1,})?|[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,})"
    r"|hf_[A-Za-z0-9_-]{12,}"
    r"|github_pat_[A-Za-z0-9_]{12,}"
    r"|gh[pousr]_[A-Za-z0-9_]{12,}"
    r"|AIza[0-9A-Za-z_-]{16,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|xox[baprs]-[0-9A-Za-z-]{10,})\b"
)
_WIN_USER_PATH_RE = re.compile(
    r"([A-Za-z]:[\\/]+Users[\\/]+)(?!(?:Public|Default(?:\s+User)?|All Users|<USER>|\[REDACTED-USER\])(?:[\\/;>\"'\}\]\),\s]|$))([^\\/:*?\"<>|\r\n';\}\]\),\s]+)",
    re.IGNORECASE,
)
_LINUX_HOME_PATH_RE = re.compile(
    r"(/home/)(?!(?:<USER>|linuxbrew|\[REDACTED-USER\])(?:[/;>\"'\}\]\),\s]|$))([^/\s\\:*?\"<>|\r\n';\}\]\),]+)"
)

# Key=value, -/--flag=value, -/--flag value, or "key": "value" patterns
_KV_SECRET_KEY_ALT = (
    r"(?:x-goog-api-key|x-api-key|x[_-]auth[_-]token|x[_-]csrf[_-]token|x?[_-]?csrftoken|"
    r"x?[_-]?xsrf[_-]?token|apikey|api[_-]?key|client[_-]?secret|access[_-]?token|"
    r"refresh[_-]?token|session[_-]?token|id[_-]?token|csrf[_-]?token|private[_-]?key|"
    r"proxy[_-]?pass(?:word)?|smtp[_-]?pass(?:word)?|db[_-]?pass(?:word)?|token|"
    r"secret(?:[_-]?key)?|password|passwd|pwd|auth(?:[_-]?token)?)"
)
_KV_SECRET_RE = re.compile(
    r"(?i)(?P<prefix>"
    r"(?:^|(?<=[\s(\[{,;\"'=]))--?" + _KV_SECRET_KEY_ALT
    + r"(?:[\"']?\s*(?:=|:)\s*[\"']?|\s+(?![\"']?\[REDACTED\b))"
    r"|(?<![A-Za-z0-9_-])" + _KV_SECRET_KEY_ALT + r"[\"']?\s*(?:=|:)\s*[\"']?"
    r"|(?<=-)(?<!\bnon-)\b" + _KV_SECRET_KEY_ALT
    + r"[\"']?\s*(?:=|:)\s*[\"']?(?=(?-i:[^\s\"'&,;\}\])]*(?:[\d_~+/=]|[a-z][A-Z]|[A-Z]{2,}[a-z0-9])|[A-Za-z0-9]{12,}))"
    r")"
    r"(?!\[REDACTED\b|(?:bearer|basic|token|apikey|api-key)\s+\[REDACTED\b)(?P<val>[^\s,\"'&;\}\])]+)"
)

# IPv4 candidate (4 octets 0-255, preserving 5-segment OIDs while matching sentence/filename dots)
_IPV4_RE = re.compile(
    r"(?<!\d)(?<!\d\.)"
    r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"
    r"(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}"
    r"(?!\d|\.\d)"
)

# IPv6 candidate (standalone or bracketed with optional IPv4-mapped suffix and %zone ID)
_IPV6_CORE = r"(?:(?:[A-Fa-f0-9]{0,4}:){2,7}[A-Fa-f0-9]{0,4}(?:\.\d{1,3}){0,3}|::ffff:\d{1,3}(?:\.\d{1,3}){3})(?:%[A-Za-z0-9_.-]+)?"
_BRACKETED_IPV6_RE = re.compile(rf"\[({_IPV6_CORE})\]")
_IPV6_RE = re.compile(rf"(?<![A-Za-z0-9_:])({_IPV6_CORE})(?![A-Za-z0-9_:])")


def is_public_ip(ip_str: str) -> bool:
    """Return True if *ip_str* is a valid non-local / public IP address."""
    if not isinstance(ip_str, str):
        return False
    candidate = ip_str.strip()
    if candidate.startswith("[") and candidate.endswith("]"):
        candidate = candidate[1:-1]
    if "%" in candidate:
        candidate = candidate.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(candidate)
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
    candidate = match.group(1)
    bare = candidate.split("%", 1)[0]
    if "::" not in bare and bare.count(":") < 3:
        return match.group(0)
    if is_public_ip(bare):
        return REDACTED_IP
    return match.group(0)


def redact_text(text: str) -> str:
    """Scrub secrets, API keys, URL userinfo, and public IPs from text."""
    if not isinstance(text, str):
        if text is None:
            return ""
        text = str(text)
    if not text:
        return text
    cleaned = _URL_USERINFO_RE.sub(_replace_url_userinfo, text)
    cleaned = _NONNUMERIC_PORT_USERINFO_RE.sub(rf"\1{REDACTED_SECRET}@", cleaned)
    cleaned = _AUTH_HEADER_RE.sub(rf"\g<1>{REDACTED_SECRET}", cleaned)
    cleaned = _TOKEN_PREFIX_RE.sub(REDACTED_SECRET, cleaned)
    cleaned = _KV_SECRET_RE.sub(rf"\g<prefix>{REDACTED_SECRET}", cleaned)
    cleaned = _WIN_USER_PATH_RE.sub(rf"\1{REDACTED_USER}", cleaned)
    cleaned = _LINUX_HOME_PATH_RE.sub(rf"\1{REDACTED_USER}", cleaned)
    cleaned = _BRACKETED_IPV6_RE.sub(_replace_ipv6, cleaned)
    cleaned = _IPV6_RE.sub(_replace_ipv6, cleaned)
    cleaned = _IPV4_RE.sub(_replace_ipv4, cleaned)
    return cleaned


_METADATA_HOSTS = frozenset({
    "metadata.google.internal",
    "metadata.goog",
    "metadata.azure.internal",
    "metadata.tencentyun.com",
    "instance-data",
    "metadata",
    "169.254.169.254",
    "168.63.129.16",
    "192.0.0.192",
    "100.100.100.200",
    "fd00:ec2::254",
})
_METADATA_IPS = frozenset({
    "169.254.169.254",
    "169.254.170.2",
    "168.63.129.16",
    "192.0.0.192",
    "100.100.100.200",
    "fd00:ec2::254",
})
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
    if not isinstance(base_url, str):
        raise ValueError("Endpoint URL must be a string")
    raw = base_url
    low_raw = raw.lower()
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw) or any(tok in low_raw for tok in ("%0d", "%0a", "%09", "%00")):
        raise ValueError("Endpoint URL contains invalid control characters")
    cleaned = raw.strip().rstrip("/")
    if not cleaned:
        raise ValueError("Endpoint URL must not be empty")
    try:
        parsed = urlsplit(cleaned)
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f"Malformed HTTP(S) endpoint URL: {sanitize_url(cleaned)}") from exc
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid HTTP(S) endpoint URL: {sanitize_url(cleaned)}")
    raw_host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not raw_host or any(ch.isspace() for ch in raw_host):
        raise ValueError(f"Invalid endpoint host: {sanitize_url(cleaned)}")
    hostname = raw_host
    if hostname in _METADATA_HOSTS or hostname.endswith((".internal", ".onion", ".local", ".localdomain", ".home.arpa", ".lan", ".arpa", ".invalid")):
        raise ValueError(f"Endpoint host rejected by metadata SSRF guard: {sanitize_url(cleaned)}")
    try:
        addr = ipaddress.ip_address(hostname.split("%", 1)[0])
        if _is_blocked_endpoint_ip(addr):
            raise ValueError(f"Endpoint IP rejected by link-local/metadata SSRF guard: {sanitize_url(cleaned)}")
        return cleaned
    except ValueError as exc:
        if "SSRF guard" in str(exc):
            raise

    # Catch alternative integer/hex/octal IPv4 forms (e.g. 0xa9fea9fe, 2852039166, 0251.0376.0251.0376) offline.
    try:
        packed = socket.inet_aton(hostname)
        alt_addr = ipaddress.IPv4Address(packed)
    except OSError:
        alt_addr = None
    if alt_addr is not None and _is_blocked_endpoint_ip(alt_addr):
        raise ValueError(f"Endpoint IP rejected by link-local/metadata SSRF guard: {sanitize_url(cleaned)}")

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
    if not isinstance(url, str):
        return "" if url is None else redact_text(str(url))
    raw = url.strip()
    if not raw:
        return ""
    try:
        token_sentinel = "203.0.113.254" if REDACTED_IP in raw and "203.0.113.254" not in raw else None
        parse_target = raw.replace(REDACTED_IP, token_sentinel) if token_sentinel else raw
        parts = urlsplit(parse_target)
        if parts.scheme and parts.netloc:
            hostname = parts.hostname or ""
            port = parts.port
            if token_sentinel and hostname == token_sentinel:
                host_repr = REDACTED_IP
            elif hostname and is_public_ip(hostname):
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


_DANGEROUS_REPARSE_TAGS = {0xA000000C, 0xA0000003}


def has_control_chars(value: str) -> bool:
    """Return True if *value* contains ASCII control characters (0x00-0x1f or 0x7f)."""
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _coerce_safe_path_str(path: Any) -> Optional[str]:
    """Return validated filesystem path string or None on invalid/blank/control input."""
    try:
        raw = os.fspath(path)
    except (TypeError, ValueError):
        return None
    if not isinstance(raw, str) or not raw.strip() or has_control_chars(raw):
        return None
    return raw


def is_symlink_or_reparse(path: object) -> bool:
    """Return True if *path* is invalid, unreadable, or a symlink/NTFS junction/mount (fail-closed)."""
    raw = _coerce_safe_path_str(path)
    if raw is None:
        return True
    try:
        if os.path.islink(raw):
            return True
        st = os.lstat(raw)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if stat.S_ISLNK(getattr(st, "st_mode", 0)):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    if attrs & 0x400:
        tag = getattr(st, "st_reparse_tag", 0)
        return tag == 0 or tag in _DANGEROUS_REPARSE_TAGS
    return False


def has_symlink_or_reparse_ancestor(path: object) -> bool:
    """Return True if *path* or any non-root ancestor directory is invalid, unreadable, or a symlink/reparse point."""
    raw = _coerce_safe_path_str(path)
    if raw is None:
        return True
    try:
        candidate = Path(os.path.abspath(raw))
    except (OSError, ValueError):
        return True
    for check_path in (candidate, *candidate.parents):
        if check_path.parent == check_path:
            continue
        if is_symlink_or_reparse(check_path):
            return True
    return False


def atomic_write_text(path: Union[str, Path], content: str, encoding: str = "utf-8") -> Path:
    """Write text atomically, rejecting control characters and symlink/reparse paths."""
    raw = str(path)
    if not raw.strip() or has_control_chars(raw):
        raise ValueError("Invalid output path (empty or contains control characters)")
    target = Path(path)
    if is_symlink_or_reparse(target.parent) or has_symlink_or_reparse_ancestor(target):
        raise ValueError(f"Unsafe symlink/reparse parent directory refused: {target.parent}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if is_symlink_or_reparse(target.parent) or has_symlink_or_reparse_ancestor(target.parent):
        raise ValueError(f"Unsafe symlink/reparse parent directory refused: {target.parent}")
    if is_symlink_or_reparse(target):
        raise ValueError(f"Unsafe symlink/reparse target refused: {target}")

    fd, tmp_name = tempfile.mkstemp(prefix=".lb_", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        if is_symlink_or_reparse(target) or has_symlink_or_reparse_ancestor(target):
            raise ValueError(f"Unsafe symlink/reparse target refused: {target}")
        os.replace(tmp_path, target)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return target


_DEFAULT_MAX_INPUT_BYTES = 2 * 1024 * 1024


def read_safe_input_bytes(
    path: Union[str, Path],
    *,
    max_bytes: Optional[int] = None,
    label: str = "input file",
) -> bytes:
    """Read a regular local file safely with fail-closed lstat/fstat (dev, ino) TOCTOU and byte bounds."""
    limit = _DEFAULT_MAX_INPUT_BYTES if max_bytes is None else max_bytes
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("max_bytes must be a positive integer")
    raw = _coerce_safe_path_str(path)
    if raw is None:
        raise ValueError(f"Invalid {label} path (empty, non-path, or contains control characters)")
    candidate = Path(raw)
    if is_symlink_or_reparse(candidate) or has_symlink_or_reparse_ancestor(candidate):
        raise ValueError(f"Unsafe symlink/reparse {label} refused: {candidate}")
    try:
        st_lstat = os.lstat(candidate)
        st_effective = candidate.stat()
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise ValueError(f"{label} not found: {candidate}") from exc
    except OSError as exc:
        raise ValueError(f"Cannot inspect {label}: {redact_text(str(exc))}") from exc
    if not stat.S_ISREG(getattr(st_lstat, "st_mode", 0)) or not stat.S_ISREG(getattr(st_effective, "st_mode", 0)):
        raise ValueError(f"{label} is not a regular file: {candidate}")
    if getattr(st_lstat, "st_size", 0) > limit or getattr(st_effective, "st_size", 0) > limit:
        raise ValueError(f"{label} exceeds {limit} byte limit: {candidate}")
    if is_symlink_or_reparse(candidate) or has_symlink_or_reparse_ancestor(candidate):
        raise ValueError(f"Unsafe symlink/reparse {label} refused: {candidate}")
    with open(candidate, "rb") as fh:
        st_fd = os.fstat(fh.fileno())
        if not stat.S_ISREG(getattr(st_fd, "st_mode", 0)):
            raise ValueError(f"{label} is not a regular file: {candidate}")
        fd_size = getattr(st_fd, "st_size", None)
        if fd_size is not None and fd_size > limit:
            raise ValueError(f"{label} exceeds {limit} byte limit: {candidate}")
        l_dev = getattr(st_lstat, "st_dev", None)
        l_ino = getattr(st_lstat, "st_ino", None)
        f_dev = getattr(st_fd, "st_dev", None)
        f_ino = getattr(st_fd, "st_ino", None)
        if (
            l_dev is not None
            and l_ino is not None
            and f_dev is not None
            and f_ino is not None
            and (l_dev or l_ino or f_dev or f_ino)
            and (f_dev, f_ino) != (l_dev, l_ino)
        ):
            raise ValueError(f"{label} changed during read (TOCTOU mismatch): {candidate}")
        data = fh.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{label} exceeds {limit} byte limit: {candidate}")
    return data


def read_safe_text_file(
    path: Union[str, Path],
    *,
    max_bytes: Optional[int] = None,
    encoding: str = "utf-8-sig",
    label: str = "input file",
) -> str:
    """Decode a validated, bounded regular local file using *encoding*."""
    data = read_safe_input_bytes(path, max_bytes=max_bytes, label=label)
    try:
        return data.decode(encoding)
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} is not valid {encoding}: {path}") from exc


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
