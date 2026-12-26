"""Cross-platform, Windows encoding, remote script LF, and real CLI subprocess tests."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from gpu_router.backends import colab_backend as cb
from gpu_router.backends import kaggle_backend as kb
from gpu_router.cli import app as cli_app
from gpu_router.config import RouterConfig, load_state, save_state, update_state
from gpu_router.logging_utils import get_logger
from gpu_router.platform_utils import (
    configure_stdio_utf8,
    is_pid_alive,
    provider_install_command,
    provider_install_hint,
)
from gpu_router.proxy_client import stop_proxy

REMOTE_DIR = Path(__file__).resolve().parent.parent / "src" / "gpu_router" / "remote"


def test_remote_scripts_use_lf_endings() -> None:
    for p in REMOTE_DIR.iterdir():
        if p.is_file():
            assert b"\r\n" not in p.read_bytes(), f"CRLF found in {p}"


def test_colab_script_reader_normalizes_crlf() -> None:
    with tempfile.TemporaryDirectory() as td:
        fake_sh = Path(td) / "colab_server.sh"
        fake_sh.write_bytes(b"#!/usr/bin/env bash\r\nset -euo pipefail\r\necho ok\r\n")
        with patch.object(cb, "COLAB_SCRIPT_PATH", fake_sh):
            out = cb._read_colab_script_lf()
            assert b"\r" not in out and out == b"#!/usr/bin/env bash\nset -euo pipefail\necho ok\n"


def test_kaggle_python_resolves_uv_tool_trampoline() -> None:
    with tempfile.TemporaryDirectory() as td:
        trampoline = Path(td) / "local_bin" / "kaggle.exe"
        trampoline.parent.mkdir(parents=True)
        trampoline.write_bytes(b"MZfake-pe-binary")
        uv_py = Path(td) / "uv_tools" / "kaggle" / "Scripts" / "python.exe"
        uv_py.parent.mkdir(parents=True)
        uv_py.write_bytes(b"fake-python")
        with (
            patch.object(kb, "_kaggle_bin", return_value=str(trampoline)),
            patch.dict(os.environ, {"UV_TOOL_DIR": str(Path(td) / "uv_tools")}),
        ):
            assert kb._kaggle_python() == str(uv_py)


def test_is_pid_alive_and_stop_proxy_clears_pid() -> None:
    assert is_pid_alive(os.getpid()) is True
    assert is_pid_alive(999999999) is False
    configure_stdio_utf8()
    get_logger("gpu_router.test").debug("logger smoke test")

    orig = load_state()
    try:
        update_state(lambda s: setattr(s, "proxy_pid", 999999999))
        with (
            patch("gpu_router.proxy_client.terminate_pid"),
            patch("gpu_router.proxy_client.is_pid_alive", return_value=False),
        ):
            assert stop_proxy(RouterConfig(proxy_port=1)) is True
        assert load_state().proxy_pid is None
    finally:
        save_state(orig)


def test_provider_install_command_prefers_uv() -> None:
    with patch("gpu_router.platform_utils.cli_available", side_effect=lambda n: (n == "uv", "uv")):
        assert provider_install_command("kaggle") == ["uv", "tool", "install", "kaggle"]
        assert provider_install_hint("colab") == "uv tool install google-colab-cli"


def test_cli_validation_and_real_subprocess_utf8_off() -> None:
    runner = CliRunner()
    res_bad = runner.invoke(cli_app, ["config", "set", "require_proxy_auth", "banana"])
    assert res_bad.exit_code == 1 and "expected boolean" in res_bad.stdout
    res_bad_m = runner.invoke(cli_app, ["cache", "link", "not-a-real-model", "user/ds"])
    assert res_bad_m.exit_code == 1 and "Unknown model" in res_bad_m.stdout

    # Real subprocess invocation with PYTHONUTF8=0 (catches Windows cp1251/cp866 crashes)
    with tempfile.TemporaryDirectory() as td:
        env = os.environ.copy()
        env["GPU_ROUTER_HOME"] = td
        env["PYTHONUTF8"] = "0"
        env["PYTHONIOENCODING"] = ""
        for args in (["version"], ["help"], ["models"], ["status"]):
            res = subprocess.run(
                [sys.executable, "-m", "gpu_router", *args],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            assert res.returncode == 0, f"{args} failed: {res.stderr}\n{res.stdout}"
            assert "UnicodeEncodeError" not in res.stderr and "Traceback" not in res.stderr
