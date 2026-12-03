"""Consistent logging across modules (console + optional run-directory file)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_FMT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    root = logging.getLogger("triage")
    if not root.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter(_FMT, "%H:%M:%S"))
        root.addHandler(h)
        root.setLevel(logging.INFO)
    return logger


def add_file_handler(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    h = logging.FileHandler(log_path)
    h.setFormatter(logging.Formatter(_FMT))
    logging.getLogger("triage").addHandler(h)
