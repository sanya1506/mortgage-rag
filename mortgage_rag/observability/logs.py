"""Structured JSON logging (one JSON object per line)."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "data", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logging.getLogger("mortgage_rag").handlers:
        root = logging.getLogger("mortgage_rag")
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        root.propagate = False
    return logger


def json_file_logger(name: str, path: Path) -> logging.Logger:
    """Logger writing JSON lines to ``path`` (used for the query log)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"mortgage_rag.file.{name}.{path}")
    if not logger.handlers:
        h = logging.FileHandler(path, encoding="utf-8")
        h.setFormatter(JsonFormatter())
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
