"""gpubindr: Multi-account Kaggle 2xT4 + Colab Free T4 + OpenRouter router for OpenCode."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("gpubindr")
except PackageNotFoundError:
    __version__ = "0.1.5"
