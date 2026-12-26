"""Lightweight rotating file logger for gpu-router (avoids silent failures)."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from gpu_router.config import LOGS_DIR

ROUTER_LOG_PATH = LOGS_DIR / "gpu-router.log"
_CONFIGURED = False


def get_logger(name: str = "gpu_router") -> logging.Logger:
    """Return a logger backed by a rotating UTF-8 file under LOGS_DIR."""
    global _CONFIGURED
    root = logging.getLogger("gpu_router")
    if not _CONFIGURED:
        root.setLevel(logging.DEBUG)
        root.propagate = False
        try:
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(
                ROUTER_LOG_PATH,
                maxBytes=1_000_000,
                backupCount=2,
                encoding="utf-8",
            )
            handler.setFormatter(
                logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
            )
            root.addHandler(handler)
            _CONFIGURED = True
        except OSError:
            root.addHandler(logging.NullHandler())
    return logging.getLogger(name)
