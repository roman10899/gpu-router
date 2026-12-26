"""Pytest configuration ensuring every test runs in an isolated GPU_ROUTER_HOME."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest


@pytest.fixture(autouse=True, scope="session")
def _isolated_router_home():
    """Never let pytest touch the user's real ~/.config or %APPDATA% gpu-router dir."""
    with tempfile.TemporaryDirectory(prefix="gpubindr-pytest-") as td:
        old = os.environ.get("GPUBINDR_HOME")
        os.environ["GPUBINDR_HOME"] = str(Path(td) / "home")
        try:
            yield
        finally:
            if old is None:
                os.environ.pop("GPUBINDR_HOME", None)
            else:
                os.environ["GPUBINDR_HOME"] = old
