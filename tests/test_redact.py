"""Tests for credential, URL userinfo, and public IP redaction."""

from __future__ import annotations

import io
import logging

from localai_bench.redact import (
    REDACTED_IP,
    REDACTED_SECRET,
    SafeRedactFilter,
    install_redact_logging,
    is_public_ip,
    redact_text,
    sanitize_data,
    sanitize_url,
)


def test_public_ip_classification():
    assert is_public_ip("8.8.8.8") is True
    assert is_public_ip("203.0.113.42") is True
    assert is_public_ip("2001:4860:4860::8888") is True

    assert is_public_ip("127.0.0.1") is False
    assert is_public_ip("192.168.1.50") is False
    assert is_public_ip("10.0.0.12") is False
    assert is_public_ip("172.16.5.4") is False
    assert is_public_ip("::1") is False


def test_redact_text_secrets_and_public_ips():
    sample = (
        "Connecting to https://alice:s3cr3tPass@203.0.113.42:11434/api/tags "
        "with Authorization: Bearer sk-proj-abcdef1234567890 and hf_xyz123456789012 "
        "while local 127.0.0.1:8765 and Python 3.9.6 stay intact, ipv6 2001:4860:4860::8888"
    )
    cleaned = redact_text(sample)

    assert "alice" not in cleaned
    assert "s3cr3tPass" not in cleaned
    assert "203.0.113.42" not in cleaned
    assert "sk-proj-abcdef1234567890" not in cleaned
    assert "hf_xyz123456789012" not in cleaned
    assert "2001:4860:4860::8888" not in cleaned

    assert REDACTED_IP in cleaned
    assert REDACTED_SECRET in cleaned
    assert "127.0.0.1:8765" in cleaned
    assert "3.9.6" in cleaned
    assert redact_text("ollama::llama3.2:latest::http://127.0.0.1:8080") == (
        "ollama::llama3.2:latest::http://127.0.0.1:8080"
    )


def test_sanitize_url_preserves_localhost_and_strips_userinfo():
    assert sanitize_url("http://user:pass@127.0.0.1:11434/api/tags?token=abc") == (
        "http://127.0.0.1:11434/api/tags"
    )
    assert sanitize_url("https://bob:pw@8.8.8.8:8080/v1") == (
        f"https://{REDACTED_IP}:8080/v1"
    )
    empty_user = redact_text("http://:mySecretPass@127.0.0.1:11434")
    assert "mySecretPass" not in empty_user
    assert REDACTED_SECRET in empty_user
    assert "127.0.0.1:11434" in empty_user


def test_sanitize_data_and_log_filter():
    nested = {
        "api_key": "sk-test-12345678901234",
        "url": "http://admin:pw@1.1.1.1:8080",
        "items": ["192.168.1.10", "8.8.4.4", "password=mysecret"],
    }
    sanitized = sanitize_data(nested)
    assert sanitized["api_key"] == REDACTED_SECRET
    assert "pw" not in sanitized["url"]
    assert "1.1.1.1" not in sanitized["url"]
    assert sanitized["items"][0] == "192.168.1.10"
    assert sanitized["items"][1] == REDACTED_IP
    assert "mysecret" not in sanitized["items"][2]

    filt = SafeRedactFilter()
    record = logging.LogRecord("test", logging.INFO, __file__, 1, "IP %s key=%s", ("8.8.8.8", "sk-1234567890abcdef"), None)
    assert filt.filter(record) is True
    formatted = record.getMessage()
    assert "8.8.8.8" not in formatted
    assert "sk-1234567890abcdef" not in formatted
    assert REDACTED_IP in formatted
    assert REDACTED_SECRET in formatted


def test_install_redact_logging_scrubs_child_logger_records():
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    root = logging.getLogger()
    old_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        install_redact_logging()
        logging.getLogger("localai_bench.clients").info(
            "Child log 8.8.8.8 token=sk-childsecret123456"
        )
        logged = buf.getvalue()
        assert "8.8.8.8" not in logged
        assert "sk-childsecret123456" not in logged
        assert REDACTED_IP in logged
        assert REDACTED_SECRET in logged
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)
