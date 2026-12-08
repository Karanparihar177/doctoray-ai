"""HTTP server entrypoint for running appointment summarization in a dedicated container."""
from __future__ import annotations

import threading
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from src.core.config import get_settings
from src.core.logging import setup_logging
from src.pipeline.runner import run

_settings = get_settings()
_semaphore = threading.Semaphore(_settings.server.max_concurrent)
setup_logging(_settings.log_level)

app = FastAPI(title="Doctoray AI Summarizer", version="1.0.0")


class SummarizeRequest(BaseModel):
    appointment_id: int | str
    dry_run: bool = False


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/summarize")
def summarize(
    payload: SummarizeRequest,
    x_api_key: str | None = Header(default=None),
) -> dict[str, Any]:
    api_key = _settings.server.summarizer_api_key
    if api_key and x_api_key != api_key:
        raise HTTPException(status_code=401, detail="Unauthorized")

    try:
        _settings.validate_runtime()
    except RuntimeError as exc:
        return {
            "appointment_id": str(payload.appointment_id),
            "status": "failed",
            "exitCode": 4,
            "exit_code": 4,
            "retryable": False,
            "error": str(exc),
        }

    with _semaphore:
        result = run(str(payload.appointment_id), settings=_settings, dry_run=payload.dry_run)

    return {
        **result,
        "exitCode": result.get("exit_code"),
    }
