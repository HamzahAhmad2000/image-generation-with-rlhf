"""Structured, colorised logging for Python services."""

from __future__ import annotations

import logging
import os
import sys
from typing import Dict

_LEVEL_COLORS: Dict[int, str] = {
    logging.DEBUG: "\x1b[36m",  # cyan
    logging.INFO: "\x1b[32m",  # green
    logging.WARNING: "\x1b[33m",  # yellow
    logging.ERROR: "\x1b[31m",  # red
    logging.CRITICAL: "\x1b[35m",  # magenta
}
RESET = "\x1b[0m"


class ColourFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        color = _LEVEL_COLORS.get(record.levelno, "")
        message = super().format(record)
        if color:
            message = f"{color}{message}{RESET}"
        return message


def _build_handler() -> logging.Handler:
    handler = logging.StreamHandler(sys.stdout)
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    handler.setFormatter(ColourFormatter(fmt))
    return handler


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger with sensible defaults."""
    level = os.getenv("LOG_LEVEL", "INFO").upper()
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = _build_handler()
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(level)
    return logger


__all__ = ["get_logger"]
