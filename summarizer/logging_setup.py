"""JSON-lines logging on STDERR (stdout is reserved for the final JSON result so Node can parse it)."""
from __future__ import annotations

import contextvars
import json
import logging
import sys
from datetime import datetime, timezone

appointment_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("appointment_id", default=None)


class _Filter(logging.Filter):
    def filter(self, record):
        record.appointment_id = appointment_id_var.get()
        return True


class _Json(logging.Formatter):
    def format(self, record):
        payload = {"ts": datetime.now(timezone.utc).isoformat(), "level": record.levelname, "logger": record.name,
                   "msg": record.getMessage(), "appointment_id": getattr(record, "appointment_id", None)}
        payload.update(getattr(record, "fields", None) or {})
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_Json())
    handler.addFilter(_Filter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    for noisy in ("httpx", "httpcore", "urllib3", "botocore", "boto3", "s3transfer"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def log_event(logger: logging.Logger, msg: str, **fields) -> None:
    logger.info(msg, extra={"fields": fields})
