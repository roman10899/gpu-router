"""Pytest configuration ensuring every test runs in an isolated GPU_ROUTER_HOME."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest


@pytest.fixture(autouse=True, scope="session")
def _isolated_router_home():
    """Never let pytest touch the user's real ~/.config or %APPDATA% gpu-router dir."""
    with tempfile.TemporaryDirectory(prefix="gpu-router-pytest-") as td:
        old = os.environ.get("GPU_ROUTER_HOME")
        os.environ["GPU_ROUTER_HOME"] = str(Path(td) / "home")
        try:
            yield
        finally:
            if old is None:
                os.environ.pop("GPU_ROUTER_HOME", None)
            else:
                os.environ["GPU_ROUTER_HOME"] = old
