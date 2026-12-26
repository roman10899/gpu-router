"""Pytest configuration ensuring every test runs in an isolated GPUBINDR_HOME."""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from pathlib import Path

# Set BEFORE any test module imports `gpubindr.config` so real user config/logs are never touched.
_PYTEST_HOME_TMP = tempfile.mkdtemp(prefix="gpubindr-pytest-")
os.environ["GPUBINDR_HOME"] = str(Path(_PYTEST_HOME_TMP) / "home")


def _cleanup_pytest_home() -> None:
    shutil.rmtree(_PYTEST_HOME_TMP, ignore_errors=True)


atexit.register(_cleanup_pytest_home)
