"""The JSON bodies sent to your Node.js backend.

*** This is the one file to edit if your store-transcript / store-summary endpoints expect different field names. ***
"""
from __future__ import annotations

from datetime import datetime, timezone

from src.summarization.doc_schemas import DocumentSummary
from src.summarization.schemas import ClinicalSummary


def _summary_metrics(meta: dict) -> dict | None:
    metrics = meta.get("metrics")
    if not isinstance(metrics, dict):
        return None
    tokens = metrics.get("llm_tokens") if isinstance(metrics.get("llm_tokens"), dict) else {}
    costs = metrics.get("cost_usd") if isinstance(metrics.get("cost_usd"), dict) else {}
    return {
        "total_ms": metrics.get("total_ms", 0),
        "llm_tokens": {"input": tokens.get("input", 0), "output": tokens.get("output", 0)},
        "cost_usd": {"stt": costs.get("stt", 0), "llm": costs.get("llm", 0), "total": costs.get("total", 0)},
    }


def build_transcript_payload(
    raw: dict,
    text: str,
    status: int = 1,
    error_message: str | None = None,
    error: dict | None = None,
) -> dict:
    payload: dict = {
        "transcript": text,  # readable text: "[00:12] SPEAKER_0: ..."
        "status": status,  # 1 = success, 2 = failed
        "segments": raw.get("segments", []),  # [{start, end, speaker, text}]
        "language": raw.get("language"),
        "durationSeconds": raw.get("duration_seconds"),
        "provider": raw.get("provider"),
        "model": raw.get("model"),
    }
    if status == 2 or error_message is not None or error is not None:
        payload["errorMessage"] = error_message
        payload["error"] = error
    return payload


def build_document_summary_payload(
    summary: DocumentSummary | None,
    markdown: str,
    meta: dict,
    status: int = 1,
    error_message: str | None = None,
    error: dict | None = None,
) -> dict:
    payload: dict = {
        "summary": markdown,
        "summaryJson": summary.model_dump() if summary is not None else None,
        "documentType": summary.document_type if summary is not None else meta.get("document_type"),
        "status": status,  # 1 = success, 2 = failed
        "metadata": {
            "generatedAt": datetime.now(timezone.utc).isoformat(),
            "sourceType": "document",
            "model": meta.get("model"),
            "guardrailsPassed": meta.get("guardrails_passed"),
            "urgentFlags": meta.get("urgent_flags", []),
            "aiGenerated": True,
        },
        "metrics": _summary_metrics(meta),
    }
    if status == 2 or error_message is not None or error is not None:
        payload["errorMessage"] = error_message
        payload["error"] = error
    return payload


def build_summary_payload(
    summary: ClinicalSummary | None,
    markdown: str,
    meta: dict,
    status: int = 1,
    error_message: str | None = None,
    error: dict | None = None,
) -> dict:
    payload: dict = {
        "summary": markdown,  # readable text for display
        "summaryJson": summary.model_dump() if summary is not None else None,  # structured version (with evidence quotes)
        "status": status,  # 1 = success, 2 = failed
        "metadata": {
            "generatedAt": datetime.now(timezone.utc).isoformat(),
            "model": meta.get("model"),
            "guardrailsPassed": meta.get("guardrails_passed"),
            "urgentFlags": meta.get("urgent_flags", []),
            "aiGenerated": True,
        },
        "metrics": _summary_metrics(meta),
    }
    if status == 2 or error_message is not None or error is not None:
        payload["errorMessage"] = error_message
        payload["error"] = error
    return payload
