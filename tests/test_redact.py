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
        "http://0xa9fea9fe/latest/meta-data",
        "http://2852039166/latest/meta-data",
        "http://0251.0376.0251.0376/latest/meta-data",
    ):
        with pytest.raises(ValueError):
            validate_endpoint_url(blocked)


def test_trailing_dot_ipv4_oid_preservation_and_bracketed_delimiters():
    from localai_bench.redact import REDACTED_IP, REDACTED_USER

    sample = (
        "Failed on 203.0.113.5. File bench_198.51.100.7.json "
        "oid=1.2.3.4.5 snmp=1.3.6.1.4.1 "
        r"[Bearer brSec1234] [C:\Users\abdelrahman] [/home/abdelrahman]"
    )
    once = redact_text(sample)
    assert f"Failed on {REDACTED_IP}." in once
    assert f"bench_{REDACTED_IP}.json" in once
    assert "203.0.113.5" not in once
    assert "198.51.100.7" not in once
    assert "oid=1.2.3.4.5" in once
    assert "snmp=1.3.6.1.4.1" in once
    assert f"[Bearer {REDACTED_SECRET}]" in once
    assert rf"[C:\Users\{REDACTED_USER}]" in once
    assert f"[/home/{REDACTED_USER}]" in once
    assert redact_text(once) == once


def test_cycle278_json_user_path_boundaries_sg_period_port_and_host_space_guards():
    import json
    import pytest
    from localai_bench.redact import REDACTED_USER, validate_endpoint_url

    json_line = (
        r'{"win":"C:\\Users\\abdelrahman","nix":"/home/abdelrahman",'
        r'"pub":"C:/Users/Public","brew":"/home/linuxbrew","note":"SG.Abcdef123456."}'
    )
    scrubbed_json = redact_text(json_line)
    parsed = json.loads(scrubbed_json)
    assert parsed["win"] == rf"C:\Users\{REDACTED_USER}"
    assert parsed["nix"] == f"/home/{REDACTED_USER}"
    assert parsed["pub"] == "C:/Users/Public"
    assert parsed["brew"] == "/home/linuxbrew"
    assert parsed["note"] == f"{REDACTED_SECRET}."

    delimited = (
        r"win=C:\Users\abdelrahman,role=admin nix=/home/abdelrahman} "
        r"(C:\Users\abdelrahman) (/home/abdelrahman) logged C:\Users\abdelrahman ok"
    )
    once = redact_text(delimited)
    assert rf"win=C:\Users\{REDACTED_USER},role=admin" in once
    assert f"nix=/home/{REDACTED_USER}}}" in once
    assert rf"(C:\Users\{REDACTED_USER})" in once
    assert f"(/home/{REDACTED_USER})" in once
    assert rf"logged C:\Users\{REDACTED_USER} ok" in once
    assert redact_text(once) == once

    for bad_url in ("http://127.0.0.1:99999", "http://bad host.example:11434"):
        with pytest.raises(ValueError):
            validate_endpoint_url(bad_url)


def test_cycle301_paren_sg_tab_ssrf_api_header_and_finite_comparison_metrics():
    import pytest
    from localai_bench.benchmark import build_comparison_matrix
    from localai_bench.clients import _build_headers
    from localai_bench.exporter import compare_runs
    from localai_bench.redact import validate_endpoint_url

    redacted_auth = redact_text("header (Bearer topsecret999) done")
    assert redacted_auth.endswith(") done")
    assert "topsecret999" not in redacted_auth

    redacted_kv = redact_text("cfg (api_key=my_secret_key_123) ok")
    assert redacted_kv.endswith(") ok")
    assert "my_secret_key_123" not in redacted_kv

    redacted_sg = redact_text("mail key SG.abcdefgh.ijkl here")
    assert "SG.abcdefgh.ijkl" not in redacted_sg

    with pytest.raises(ValueError):
        validate_endpoint_url("http://127.0.0.1:11434/api%09tags")

    with pytest.raises(ValueError):
        _build_headers("valid-token\tinjected")

    cmp_res = compare_runs(
        {
            "id": "base",
            "comparison": {
                "model_summary": [
                    {
                        "provider": "ollama",
                        "model": "qwen2.5",
                        "avg_tokens_per_sec": "bad",
                        "avg_ttft_ms": True,
                    }
                ]
            },
        },
        {
            "id": "cand",
            "comparison": {
                "model_summary": [
                    {
                        "provider": "ollama",
                        "model": "qwen2.5",
                        "avg_tokens_per_sec": 40.0,
                        "avg_ttft_ms": "NaN",
                    }
                ]
            },
        },
    )
    row = cmp_res["models"][0]
    assert row["baseline_tps"] is None
    assert row["candidate_tps"] == 40.0
    assert row["baseline_ttft_ms"] is None
    assert row["candidate_ttft_ms"] is None
    assert row["ttft_delta_ms"] is None

    matrix = build_comparison_matrix(
        [
            {
                "prompt_id": "p1",
                "provider": "ollama",
                "model": "corrupt",
                "endpoint_url": "http://127.0.0.1:11434",
                "status": "ok",
                "tokens_per_sec": True,
                "ttft_ms": "NaN",
                "total_ms": float("inf"),
            },
            {
                "prompt_id": "p1",
                "provider": "ollama",
                "model": "healthy",
                "endpoint_url": "http://127.0.0.1:11434",
                "status": "ok",
                "tokens_per_sec": 32.5,
                "ttft_ms": 120.0,
                "total_ms": 480.0,
            },
        ]
    )
    p1 = matrix["prompts"][0]
    assert p1["fastest_tps_model"] == "healthy"
    assert p1["lowest_ttft_model"] == "healthy"
    assert p1["lowest_total_ms_model"] == "healthy"


def test_cycle351_nonnumeric_port_extended_secrets_ancestor_guards_and_client_validation(
    tmp_path: Path,
    monkeypatch,
):
    import os
    import stat
    from types import SimpleNamespace

    import pytest
    from fastapi import HTTPException

    from localai_bench import __main__ as cli
    from localai_bench.clients import _build_client_timeout, probe_endpoint
    from localai_bench.redact import atomic_write_text, has_symlink_or_reparse_ancestor, is_symlink_or_reparse
    from localai_bench.storage import BenchmarkStore

    # 1. nonnumeric port + extended secrets + non-str guards + idempotency
    raw = (
        "InvalidURL: nonnumeric port: 'alice:SuperPass99@198.51.100.42' "
        "proxy_password=pSecret1 smtp_pass=sSecret2 db_password=dSecret3 "
        "session_token=sess4 csrf_token=csrf5 x-csrf-token: xcsrf6 x-auth-token: xauth7"
    )
    once = redact_text(raw)
    for leaked in (
        "alice",
        "SuperPass99",
        "pSecret1",
        "sSecret2",
        "dSecret3",
        "sess4",
        "csrf5",
        "xcsrf6",
        "xauth7",
        "198.51.100.42",
    ):
        assert leaked not in once
    assert REDACTED_SECRET in once
    assert REDACTED_IP in once
    assert redact_text(once) == once
    assert redact_text(None) == ""  # type: ignore[arg-type]
    assert redact_text(12345) == "12345"  # type: ignore[arg-type]
    assert is_public_ip(None) is False  # type: ignore[arg-type]
    assert sanitize_url(None) == ""  # type: ignore[arg-type]

    sanitized_dict = sanitize_data(
        {
            "proxy_password": "p1",
            "smtp_pass": "s2",
            "session_token": "t3",
            "csrf_token": "c4",
            "x-csrf-token": "xc5",
        }
    )
    assert all(val == REDACTED_SECRET for val in sanitized_dict.values())

    # 2. Ancestor junction guard on atomic_write_text, BenchmarkStore, CLI prompt file, and OneDrive pass-through
    safe_dir = tmp_path / "parent_dir"
    safe_dir.mkdir()
    nested_out = safe_dir / "sub" / "out.txt"
    nested_db = safe_dir / "db_sub" / "bench.sqlite"
    prompt_file = safe_dir / "prompt.txt"
    prompt_file.write_text("Hello world", encoding="utf-8")
    assert has_symlink_or_reparse_ancestor(nested_out) is False

    real_lstat = os.lstat

    def _onedrive_lstat(path_arg, *args, **kwargs):
        if os.fspath(path_arg) == str(safe_dir):
            return SimpleNamespace(
                st_mode=stat.S_IFDIR | 0o755,
                st_file_attributes=0x400,
                st_reparse_tag=0x9000101A,
            )
        return real_lstat(path_arg, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(os, "lstat", _onedrive_lstat)
        assert is_symlink_or_reparse(safe_dir) is False
        assert has_symlink_or_reparse_ancestor(nested_out) is False

    def _junction_parent_lstat(path_arg, *args, **kwargs):
        if os.fspath(path_arg) == str(safe_dir):
            return SimpleNamespace(
                st_mode=stat.S_IFDIR | 0o755,
                st_file_attributes=0x400,
                st_reparse_tag=0xA0000003,
            )
        return real_lstat(path_arg, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(os, "lstat", _junction_parent_lstat)
        assert has_symlink_or_reparse_ancestor(nested_out) is True
        with pytest.raises(ValueError, match="Unsafe symlink/reparse"):
            atomic_write_text(nested_out, "data")
        with pytest.raises(ValueError, match="Unsafe symlink/reparse"):
            BenchmarkStore(db_path=nested_db)
        rc = cli.main(
            [
                "bench",
                "--model",
                "m1",
                "--prompt-file",
                str(prompt_file),
                "--db",
                str(tmp_path / "other.sqlite"),
            ]
        )
        assert rc == 2

    # 3. _build_client_timeout rejects non-positive values & probe_endpoint handles non-dict JSON cleanly
    for bad_timeout in (0.0, -5.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            _build_client_timeout(bad_timeout)  # type: ignore[arg-type]

    class _FakeListResp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self):
            return ["unexpected-list"]

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def get(self, *args, **kwargs):
            return _FakeListResp()

    with monkeypatch.context() as m:
        import httpx

        m.setattr(httpx, "Client", _FakeClient)
        probe_res = probe_endpoint("Weird Ollama", "ollama", "http://127.0.0.1:11434")
        assert probe_res["online"] is False
        assert "non-object JSON" in probe_res["error"]

    # 4. server "/" fails closed when template ancestor is a reparse point
    from fastapi.testclient import TestClient
    from localai_bench import server as srv

    app = srv.create_app(db_path=tmp_path / "srv.sqlite")
    client = TestClient(app)
    with monkeypatch.context() as m:
        m.setattr(srv, "has_symlink_or_reparse_ancestor", lambda _p: True)
        resp = client.get("/")
        assert resp.status_code == 500


def test_cycle373_imds_local_xsrf_userinfo_cli_utf8_and_dns_rebinding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Azure/Oracle IMDS & .local SSRF blocking, XSRF scrubbing, non-str api_key, DNS-rebinding Host checks, and cp1252 Arabic export."""
    import io
    import pytest
    from localai_bench import __main__ as cli, clients, server as srv, storage
    from localai_bench.redact import validate_endpoint_url

    # 1. IMDS + .local SSRF rejection
    for blocked in (
        "http://168.63.129.16/metadata/instance",
        "http://192.0.0.192/opc/v2/instance/",
        "http://metadata.azure.internal/metadata",
        "http://metadata.tencentyun.com/latest/meta-data",
        "http://ollama.local:11434",
    ):
        with pytest.raises(ValueError):
            validate_endpoint_url(blocked)

    # 2. Bracketed/zone IP classification & csrftoken/xsrf redaction
    assert is_public_ip("[8.8.8.8]") is True
    assert is_public_ip("[2001:4860:4860::8888%eth0]") is True
    assert is_public_ip("[::1%lo]") is False

    scrubbed = redact_text("csrftoken=djToken99 X-XSRF-Token: axToken88 host=93.184.216.34")
    assert "djToken99" not in scrubbed
    assert "axToken88" not in scrubbed
    assert "93.184.216.34" not in scrubbed
    assert REDACTED_IP in scrubbed
    san_xsrf = sanitize_data({"csrftoken": "a", "x-xsrf-token": "b", "xsrf_token": "c"})
    assert all(val == REDACTED_SECRET for val in san_xsrf.values())

    # 3. Non-str api_key handled cleanly as offline ValueError & Host header DNS-rebinding guard
    bad_key_res = clients.probe_endpoint("Bad Key", "ollama", "http://127.0.0.1:11434", api_key=123)  # type: ignore[arg-type]
    assert bad_key_res["online"] is False
    assert "must be a string" in bad_key_res["error"]

    assert srv._is_trusted_loopback_host_header("127.0.0.1:8765") is True
    assert srv._is_trusted_loopback_host_header("localhost:8765") is True
    assert srv._is_trusted_loopback_host_header("[::1]:8765") is True
    assert srv._is_trusted_loopback_host_header("evil.example:8765") is False
    assert srv._is_trusted_loopback_host_header("user:pw@127.0.0.1:8765") is False

    # 4. Windows cp1252 Arabic stdout safety on `export --format md`
    db_file = tmp_path / "ar_export.sqlite"
    store = storage.BenchmarkStore(db_path=db_file, seed_defaults=False)
    run_id = store.save_run(
        title="تقييم النماذج العربية",
        system_snapshot={"os": "Windows", "python_version": "3.11"},
        config={"temperature": 0.2},
        results=[
            {
                "provider": "ollama",
                "endpoint_url": "http://127.0.0.1:11434",
                "model": "qwen2.5:7b",
                "prompt_id": "p1",
                "prompt_label": "اختبار",
                "prompt_text": "مرحباً بالعالم",
                "output_text": "أهلاً يا عبدالرحمن",
                "ttft_ms": 12.0,
                "total_ms": 100.0,
                "tokens_out": 10,
                "tokens_per_sec": 100.0,
                "chars_per_sec": 200.0,
                "token_source": "reported",
                "status": "ok",
                "error": None,
            }
        ],
    )
    cp1252_buf = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    with monkeypatch.context() as m:
        m.setattr("sys.stdout", cp1252_buf)
        rc = cli.main(["export", "--run-id", str(run_id), "--format", "md", "--db", str(db_file)])
    assert rc == 0


def test_cycle_395_bracketed_zone_ipv6_mapped_v6_stream_dict_guard_and_csv_cr(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify bracketed/%zone/IPv4-mapped IPv6 redaction, ApiKey header scrub, S_ISLNK fallback, CSV CR norm, and Ollama stream/ps guards."""
    import json
    import os
    import stat
    from types import SimpleNamespace
    import httpx
    from localai_bench import clients, exporter, redact

    # 1. Bracketed/%zone/IPv4-mapped IPv6 + Authorization: ApiKey + partial stat S_ISLNK
    raw = (
        "peer=[2001:4860:4860::8888%eth0] bare=2001:db8::2%wlan0 mapped=::ffff:203.0.113.5%eth0 "
        "local=[fe80::1%eth0] hdr='Authorization: ApiKey keySecret991'"
    )
    cleaned = redact_text(raw)
    assert redact_text(cleaned) == cleaned
    for leak in ("2001:4860:4860::8888", "2001:db8::2", "203.0.113.5", "keySecret991", "[[REDACTED-IP]]", "%wlan0", "::ffff:"):
        assert leak not in cleaned
    assert "peer=[REDACTED-IP]" in cleaned
    assert "bare=[REDACTED-IP]" in cleaned
    assert "mapped=[REDACTED-IP]" in cleaned
    assert "local=[fe80::1%eth0]" in cleaned

    sample = tmp_path / "stub.txt"
    sample.write_text("ok", encoding="utf-8")
    monkeypatch.setattr(os.path, "islink", lambda _p: False)
    monkeypatch.setattr(os, "lstat", lambda _p: SimpleNamespace(st_mode=stat.S_IFLNK, st_file_attributes=0))
    assert redact.is_symlink_or_reparse(sample) is True
    monkeypatch.setattr(os, "lstat", lambda _p: SimpleNamespace(st_file_attributes=0))
    assert redact.is_symlink_or_reparse(sample) is False
    monkeypatch.undo()

    # 2. CSV export normalizes bare CR cleanly
    csv_out = exporter.export_csv(
        {
            "id": 1,
            "title": "t",
            "created_at": "2026-12-08",
            "results": [
                {
                    "provider": "ollama\rline2",
                    "endpoint_url": "http://127.0.0.1:11434",
                    "model": "qwen2.5",
                    "prompt_id": "p1",
                    "status": "ok",
                    "total_ms": 10.0,
                }
            ],
        }
    )
    assert "ollama\nline2" in csv_out

    # 3. Ollama probe_endpoint /api/ps NaN/non-numeric tolerance + generate_prompt skips non-dict stream lines
    def _mock_transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:7b", "size": 1024}]})
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:7b", "size": "bad", "size_vram": None}]})
        if request.url.path == "/api/generate":
            body = '"non-dict-line"\n' + json.dumps({"response": "ok", "done": True, "eval_count": 1, "eval_duration": 1000000}) + "\n"
            return httpx.Response(200, content=body.encode("utf-8"))
        return httpx.Response(404)

    real_client = httpx.Client
    monkeypatch.setattr(clients.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(_mock_transport), **kw))
    probe_res = clients.probe_endpoint("Local", "ollama", "http://127.0.0.1:11434")
    assert probe_res["online"] is True
    assert probe_res["vram_allocated_mb"] == 0.0
    gen_res = clients.generate_prompt("ollama", "http://127.0.0.1:11434", "qwen2.5:7b", "hi")
    assert gen_res["status"] == "ok"
    assert gen_res["output_text"] == "ok"


def test_cycle_419_apikey_toctou_atomic_bounded_prompt_index_and_http_json_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify standalone ApiKey/Api-Key scrubbing, atomic ancestor TOCTOU, bounded prompt/HTML reads, and bounded HTTP JSON responses."""
    import json
    from types import SimpleNamespace
    import httpx
    import pytest
    from fastapi.testclient import TestClient
    from localai_bench import __main__ as cli, clients, redact, server as srv

    # 1. Standalone ApiKey/Api-Key scrubbing, prose safety, --api-key separation & idempotence
    raw = (
        "standalone ApiKey standAlone~Key12345 "
        "hdr Api-Key Proxy~Secret_99 "
        "token=ApiKey Secret~Key_1234 "
        "--api-key cliSecret99 "
        "note=the apikey is missing"
    )
    once = redact_text(raw)
    assert redact_text(once) == once
    for leak in ("standAlone~Key12345", "Proxy~Secret_99", "Secret~Key_1234", "cliSecret99"):
        assert leak not in once
    assert f"token=ApiKey {REDACTED_SECRET}" in once
    assert f"--api-key {REDACTED_SECRET}" in once
    assert "the apikey is missing" in once

    # 2. atomic_write_text catches pre-os.replace ancestor TOCTOU swap
    out_file = tmp_path / "out.md"
    calls = {"n": 0}
    real_has_anc = redact.has_symlink_or_reparse_ancestor

    def _toctou_anc(p):
        calls["n"] += 1
        if str(p).endswith("out.md") and calls["n"] >= 2:
            return True
        return real_has_anc(p)

    with monkeypatch.context() as m:
        m.setattr(redact, "has_symlink_or_reparse_ancestor", _toctou_anc)
        with pytest.raises(ValueError, match="Unsafe symlink/reparse target"):
            redact.atomic_write_text(out_file, "hello")
    assert not out_file.exists()

    # 3. TOCTOU-free bounded file reads in CLI --prompt-file & server index()
    prompt_file = tmp_path / "growing_prompt.txt"
    prompt_file.write_text("hi", encoding="utf-8")
    real_open = open

    class _GrowingPrompt:
        def fileno(self) -> int:
            return -1

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n: int = -1) -> bytes:
            return b"A" * (2 * 1024 * 1024 + 5)

    with monkeypatch.context() as m:
        m.setattr(redact.os, "fstat", lambda _fd: SimpleNamespace(st_mode=0o100644))
        m.setattr(
            "builtins.open",
            lambda *a, **k: _GrowingPrompt() if str(a[0]) == str(prompt_file) else real_open(*a, **k),
        )
        rc = cli.main(["bench", "--model", "m", "--prompt-file", str(prompt_file), "--db", str(tmp_path / "d.sqlite")])
        assert rc == 2

    # 3b. Regular-file (S_ISREG) guard blocks FIFOs/special files in read_safe_input_bytes
    with monkeypatch.context() as m:
        import stat
        m.setattr(redact.os, "fstat", lambda _fd: SimpleNamespace(st_mode=stat.S_IFIFO | 0o600))
        with pytest.raises(ValueError, match="regular file"):
            redact.read_safe_input_bytes(prompt_file)

    app = srv.create_app(db_path=tmp_path / "srv_bound.sqlite")
    http_client = TestClient(app)
    with monkeypatch.context() as m:
        m.setattr(srv, "read_safe_text_file", lambda *a, **k: (_ for _ in ()).throw(ValueError("HUD template exceeds byte limit")))
        assert http_client.get("/").status_code == 500

    # 4. Bounded HTTP JSON responses + non-dict details guard in clients.py
    def _bounded_mock_transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "tiny:1b", "details": "bad-string"}]})
        if request.url.path == "/v1/chat/completions":
            big_payload = json.dumps({"choices": [{"message": {"content": "X" * 300}}]}).encode("utf-8")
            return httpx.Response(200, headers={"content-type": "application/json"}, content=big_payload)
        return httpx.Response(404)

    real_httpx_client = httpx.Client
    with monkeypatch.context() as m:
        m.setattr(clients.httpx, "Client", lambda **kw: real_httpx_client(transport=httpx.MockTransport(_bounded_mock_transport), **kw))
        probe_ok = clients.probe_endpoint("Tag Details", "ollama", "http://127.0.0.1:11434")
        assert probe_ok["online"] is True
        assert probe_ok["models"][0]["name"] == "tiny:1b"

        m.setattr(clients, "_MAX_JSON_RESPONSE_BYTES", 16)
        oversized_probe = clients.probe_endpoint("Too Big", "ollama", "http://127.0.0.1:11434")
        assert oversized_probe["online"] is False
        assert "exceeded" in (oversized_probe["error"] or "")

        gen_oversized = clients.generate_prompt("openai", "http://127.0.0.1:11434", "tiny:1b", "hi")
        assert gen_oversized["status"] == "error"
        assert "exceeded" in (gen_oversized["error"] or "")


def test_cycle_445_hyphen_prose_cli_flags_fail_closed_toctou_and_stream_wire_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify hyphen-prose preservation, single/double CLI flags, fail-closed lstat, dev/ino TOCTOU parity, and stream wire bounds."""
    import errno
    import os
    import stat
    from types import SimpleNamespace
    import httpx
    import pytest
    from localai_bench import clients, redact

    # 1. Hyphen-prose preservation + single/double CLI flags + idempotence
    prose_and_flags = (
        "non-bearer header; non-secret value; post-token summary; pre-auth check; "
        "-api-key cliSingle99 -token singleTok88 --secret dblSec77 Bearer tokReal_123"
    )
    scrubbed = redact_text(prose_and_flags)
    assert redact_text(scrubbed) == scrubbed
    assert "non-bearer header" in scrubbed
    assert "non-secret value" in scrubbed
    assert "post-token summary" in scrubbed
    assert "pre-auth check" in scrubbed
    for secret in ("cliSingle99", "singleTok88", "dblSec77", "tokReal_123"):
        assert secret not in scrubbed
    assert f"-api-key {REDACTED_SECRET}" in scrubbed
    assert f"-token {REDACTED_SECRET}" in scrubbed
    assert f"--secret {REDACTED_SECRET}" in scrubbed
    assert f"Bearer {REDACTED_SECRET}" in scrubbed

    # 2. Fail-closed symlink/reparse checks on invalid inputs & non-ENOENT OSErrors
    for bad_path in (None, 123, "", "   ", "bad\x00path"):
        assert redact.is_symlink_or_reparse(bad_path) is True  # type: ignore[arg-type]
        assert redact.has_symlink_or_reparse_ancestor(bad_path) is True  # type: ignore[arg-type]

    probe_file = tmp_path / "safe.txt"
    probe_file.write_text("hello", encoding="utf-8")

    with monkeypatch.context() as m:
        m.setattr(os.path, "islink", lambda _p: False)
        m.setattr(os, "lstat", lambda _p: (_ for _ in ()).throw(PermissionError("denied")))
        assert redact.is_symlink_or_reparse(probe_file) is True
        m.setattr(os, "lstat", lambda _p: (_ for _ in ()).throw(OSError(errno.ELOOP, "loop")))
        assert redact.is_symlink_or_reparse(probe_file) is True
        m.setattr(os, "lstat", lambda _p: (_ for _ in ()).throw(FileNotFoundError("missing")))
        assert redact.is_symlink_or_reparse(probe_file) is False

    # 3. lstat regular-file gate before open + fstat dev/ino TOCTOU parity + fd size guard
    with monkeypatch.context() as m:
        m.setattr(redact, "is_symlink_or_reparse", lambda _p: False)
        m.setattr(redact, "has_symlink_or_reparse_ancestor", lambda _p: False)
        m.setattr(
            redact.os,
            "lstat",
            lambda _p: SimpleNamespace(st_mode=stat.S_IFIFO | 0o600, st_size=5, st_dev=1, st_ino=100),
        )
        with pytest.raises(ValueError, match="regular file"):
            redact.read_safe_input_bytes(probe_file)

        m.setattr(
            redact.os,
            "lstat",
            lambda _p: SimpleNamespace(st_mode=stat.S_IFREG | 0o644, st_size=5, st_dev=1, st_ino=100),
        )
        m.setattr(
            redact.os,
            "fstat",
            lambda _fd: SimpleNamespace(st_mode=stat.S_IFREG | 0o644, st_size=5, st_dev=1, st_ino=200),
        )
        with pytest.raises(ValueError, match="TOCTOU mismatch"):
            redact.read_safe_input_bytes(probe_file)

        m.setattr(
            redact.os,
            "fstat",
            lambda _fd: SimpleNamespace(st_mode=stat.S_IFREG | 0o644, st_size=9999999, st_dev=1, st_ino=100),
        )
        with pytest.raises(ValueError, match="byte limit"):
            redact.read_safe_input_bytes(probe_file, max_bytes=1024)

    # 4. Bounded stream wire volume & model control/empty validation in clients.generate_prompt
    bad_blank = clients.generate_prompt("ollama", "http://127.0.0.1:11434", "   ", "hi")
    assert bad_blank["status"] == "error"
    assert "Model name" in (bad_blank["error"] or "")

    bad_ctrl = clients.generate_prompt("ollama", "http://127.0.0.1:11434", "llama\x00", "hi")
    assert bad_ctrl["status"] == "error"
    assert "Model name" in (bad_ctrl["error"] or "")

    def _wire_flood_transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            # Large non-content JSON padding lines to trigger raw wire cap
            pad = " " * 24
            lines = "\n".join(f'{{"response":"","pad":"{pad}"}}' for _ in range(4))
            return httpx.Response(200, content=lines.encode("utf-8"))
        if request.url.path == "/v1/chat/completions":
            lines = "\n" * 64 + 'data: {"choices":[]}\n'
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=lines.encode("utf-8"))
        return httpx.Response(404)

    real_httpx_client = httpx.Client
    with monkeypatch.context() as m:
        m.setattr(clients, "_MAX_STREAM_WIRE_BYTES", 32)
        m.setattr(
            clients.httpx,
            "Client",
            lambda **kw: real_httpx_client(transport=httpx.MockTransport(_wire_flood_transport), **kw),
        )
        ol_flood = clients.generate_prompt("ollama", "http://127.0.0.1:11434", "llama3.2", "hi")
        assert ol_flood["status"] == "error"
        assert "wire byte limit" in (ol_flood["error"] or "")

        oa_flood = clients.generate_prompt("openai", "http://127.0.0.1:11434", "qwen2.5", "hi")
        assert oa_flood["status"] == "error"
        assert "wire byte limit" in (oa_flood["error"] or "")


def test_cycle_476_hyphen_prose_kv_csv_run_id_and_compare_markdown(tmp_path: Path) -> None:
    """Verify basic check-up/non-secret=keepme preservation, CSV run_id formula guard, and Markdown /api/runs/compare export."""
    from fastapi.testclient import TestClient
    from localai_bench import exporter
    from localai_bench.redact import redact_text
    from localai_bench.server import create_app

    sample = (
        "non-secret=keepme non-token=safe non-password=keep non-auth=keep "
        "basic check-up complete token pre-flight passed api-key read-only mode "
        "node[foo-Bearer tokNode88] Basic Secret-Auth99 Api-Key ab_cd12 "
        "app-token=\"HyphenTok88\" helper-203.0.113.77-token=secretVal99.cmd secret=RealPass12"
    )
    cleaned = redact_text(sample)
    assert redact_text(cleaned) == cleaned
    for kept in (
        "non-secret=keepme",
        "non-token=safe",
        "non-password=keep",
        "non-auth=keep",
        "basic check-up complete",
        "token pre-flight passed",
        "api-key read-only mode",
    ):
        assert kept in cleaned
    for leak in ("tokNode88", "Secret-Auth99", "ab_cd12", "HyphenTok88", "secretVal99", "RealPass12", "203.0.113.77"):
        assert leak not in cleaned
    assert "node[foo-Bearer [REDACTED-SECRET]]" in cleaned
    assert 'app-token="[REDACTED-SECRET]"' in cleaned
    assert "helper-[REDACTED-IP]-token=[REDACTED-SECRET]" in cleaned
    assert "secret=[REDACTED-SECRET]" in cleaned

    csv_injected = exporter.export_csv(
        {"id": "=CMD|'/C calc'!A0", "results": [{"provider": "ollama", "model": "qwen2.5", "status": "ok"}]}
    )
    assert "'=CMD" in csv_injected

    app = create_app(db_path=tmp_path / "compare_md.sqlite")
    store = app.state.store
    r1 = store.save_run(
        title="Baseline",
        system_snapshot={},
        config={},
        results=[{"provider": "ollama", "model": "qwen2.5:7b", "status": "ok", "ttft_ms": 120.0, "total_ms": 500.0, "tokens_out": 20, "tokens_per_sec": 40.0, "chars_per_sec": 120.0}],
    )
    r2 = store.save_run(
        title="Candidate",
        system_snapshot={},
        config={},
        results=[{"provider": "ollama", "model": "qwen2.5:7b", "status": "ok", "ttft_ms": 95.0, "total_ms": 400.0, "tokens_out": 25, "tokens_per_sec": 62.5, "chars_per_sec": 180.0}],
    )
    with TestClient(app) as client:
        res_md = client.get(f"/api/runs/compare?baseline_id={r1}&candidate_id={r2}&format=markdown&download=true")
        assert res_md.status_code == 200
        assert "text/markdown" in res_md.headers.get("content-type", "")
        assert res_md.headers.get("content-disposition") == f'attachment; filename="localai-bench-compare-{r1}-vs-{r2}.md"'
        assert "# Benchmark Run Comparison" in res_md.text
        assert "FASTER" in res_md.text
        res_json = client.get(f"/api/runs/compare?baseline_id={r1}&candidate_id={r2}")
        assert res_json.status_code == 200
        assert res_json.json()["baseline_id"] == r1



