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


def test_redact_modern_ai_and_oauth_tokens():
    sample = (
        f"groq=gsk_{'a'*20} pplx=pplx-{'b'*20} ant=sk-ant-{'c'*20} "
        f"nim=nvapi-{'d'*20} cs=csk-{'e'*20} aq=AQ.{'f'*22} sg=SG.{'g'*20}"
    )
    cleaned = redact_text(sample)
    for tok in ("gsk_", "pplx-", "sk-ant-", "nvapi-", "csk-", "AQ.", "SG."):
        assert tok not in cleaned
    assert cleaned.count(REDACTED_SECRET) == 7


def test_redact_github_pat_aws_and_windows_user_paths():
    sample = (
        r"github_pat_1234567890abcdef1234 AKIA1234567890ABCDEF "
        r"C:\Users\abdelrahman\models\qwen.gguf "
        r"C:\Users\Public\shared.txt "
        r"C:\Users\Default\cfg.json"
    )
    cleaned = redact_text(sample)
    assert "github_pat_1234567890abcdef1234" not in cleaned
    assert "AKIA1234567890ABCDEF" not in cleaned
    assert cleaned.count(REDACTED_SECRET) == 2
    assert r"C:\Users\[REDACTED-USER]\models\qwen.gguf" in cleaned
    assert r"C:\Users\Public\shared.txt" in cleaned
    assert r"C:\Users\Default\cfg.json" in cleaned
    assert redact_text(cleaned) == cleaned


def test_forward_slash_win_paths_x_api_key_and_metadata_ssrf_guard():
    import pytest
    from localai_bench.redact import validate_endpoint_url

    raw = (
        "file=C:/Users/abdelrahman/bench.sqlite pub=C:/Users/Public/ok.txt "
        "x-api-key: keySecret99 apikey=akSecret88"
    )
    once = redact_text(raw)
    twice = redact_text(once)
    assert once == twice
    assert "C:/Users/[REDACTED-USER]/bench.sqlite" in once
    assert "C:/Users/Public/ok.txt" in once
    assert "abdelrahman" not in once
    assert "keySecret99" not in once
    assert "akSecret88" not in once

    assert validate_endpoint_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    assert validate_endpoint_url("http://192.168.1.50:8080") == "http://192.168.1.50:8080"
    for blocked in (
        "http://169.254.169.254/latest/meta-data",
        "http://metadata.google.internal/computeMetadata/v1",
        "http://[fe80::1]:8080",
        "http://100.100.100.200/latest",
        "http://127.0.0.1:11434\r\n",
    ):
        with pytest.raises(ValueError):
            validate_endpoint_url(blocked)


def test_proxy_auth_quoted_kv_prose_guard_and_dns_rebinding_ssrf(monkeypatch):
    import socket
    import pytest
    from localai_bench.redact import validate_endpoint_url

    sample = (
        'Proxy-Authorization: Basic dXNlcjpwYXNz '
        'Authorization: rawtok444 '
        '--password=flagSecret password="qSec!" "client_secret": "sec_12345" '
        'x-goog-api-key: goog_9988 ghs_serviceToken1234 github_pat_1234567890abcd '
        'Basic docs explain Token bucket limits'
    )
    once = redact_text(sample)
    twice = redact_text(once)
    assert once == twice
    assert f"Proxy-Authorization: Basic {REDACTED_SECRET}" in once
    assert "dXNlcjpwYXNz" not in once
    assert f"Authorization: {REDACTED_SECRET}" in once
    assert "rawtok444" not in once
    assert "flagSecret" not in once
    assert f'password="{REDACTED_SECRET}"' in once
    assert "qSec!" not in once
    assert f'"client_secret": "{REDACTED_SECRET}"' in once
    assert "sec_12345" not in once
    assert "goog_9988" not in once
    assert "ghs_serviceToken1234" not in once
    assert "github_pat_1234567890abcd" not in once
    assert "Basic docs explain Token bucket limits" in once

    nested = sanitize_data({"client_secret": "s_123", "x-goog-api-key": "g_456"})
    assert nested["client_secret"] == REDACTED_SECRET
    assert nested["x-goog-api-key"] == REDACTED_SECRET

    for blocked in (
        "http://127.0.0.1:11434/%0d%0a",
        "http://127.0.0.1:11434/%00",
        "http://0.0.0.0:11434",
        "http://[::]:11434",
        "http://[fd00:ec2::254]/latest/meta-data",
        "http://[::ffff:169.254.169.254]/latest/meta-data",
        "http://host.internal:11434",
    ):
        with pytest.raises(ValueError):
            validate_endpoint_url(blocked)

    monkeypatch.setattr(
        "localai_bench.redact.socket.getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 0))],
    )
    with pytest.raises(ValueError, match="SSRF guard"):
        validate_endpoint_url("http://rebind.example.org:11434")


def test_linux_home_refresh_token_and_onion_localdomain_ssrf():
    import pytest
    from localai_bench.redact import REDACTED_USER, validate_endpoint_url

    raw = "linux=/home/abdelrahman/.ollama/key refresh_token=rt_secret_99"
    once = redact_text(raw)
    assert once == redact_text(once)
    assert f"/home/{REDACTED_USER}/.ollama/key" in once
    assert "abdelrahman" not in once
    assert "rt_secret_99" not in once
    assert sanitize_data({"refresh_token": "abc"})["refresh_token"] == REDACTED_SECRET

    for blocked in ("http://node.onion:11434", "http://box.localdomain:11434", "http://nas.home.arpa:11434"):
        with pytest.raises(ValueError, match="SSRF guard"):
            validate_endpoint_url(blocked)


def test_cli_flag_secrets_12char_tokens_semicolon_paths_multicast_lan_ssrf_and_malformed_url():
    import pytest
    from localai_bench.redact import REDACTED_USER, validate_endpoint_url

    raw = (
        "--api-key cliSecret99 --password qSec88 secret-key=kvSec77 "
        "AQ.Abcdef123456 SG.Abcdef123456 hf_ab-cd_123456 "
        r"win=C:\Users\Abdelrahman;cmd=ok nix=/home/abdelrahman;id "
        "Token bucket ok"
    )
    once = redact_text(raw)
    assert once == redact_text(once)
    for leaked in ("cliSecret99", "qSec88", "kvSec77", "AQ.Abcdef123456", "SG.Abcdef123456", "hf_ab-cd_123456", "Abdelrahman", "abdelrahman"):
        assert leaked not in once
    assert f"--api-key {REDACTED_SECRET}" in once
    assert f"--password {REDACTED_SECRET}" in once
    assert rf"C:\Users\{REDACTED_USER};cmd=ok" in once
    assert f"/home/{REDACTED_USER};id" in once
    assert "Token bucket ok" in once

    san = sanitize_data({"secret-key": "s1", "private-key": "s2"})
    assert san["secret-key"] == REDACTED_SECRET
    assert san["private-key"] == REDACTED_SECRET

    for blocked in (
        "http://224.0.0.1:11434",
        "http://[ff02::1]:11434",
        "http://printer.lan:11434",
        "http://host.arpa:11434",
        "http://fake.invalid:11434",
        "http://[::bad:11434",
    ):
        with pytest.raises(ValueError):
            validate_endpoint_url(blocked)




