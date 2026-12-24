"""The JSON bodies sent to your Node.js backend.

*** This is the one file to edit if your store-transcript / store-summary endpoints expect different field names. ***
"""
from __future__ import annotations

from datetime import datetime, timezone

from src.summarization.doc_schemas import DocumentSummary
from src.summarization.schemas import ClinicalSummary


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
        "metrics": meta.get("metrics"),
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
    }
    if status == 2 or error_message is not None or error is not None:
        payload["errorMessage"] = error_message
        payload["error"] = error
    return payload
