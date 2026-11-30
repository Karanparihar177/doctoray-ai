"""The JSON bodies sent to your Node.js backend.

*** This is the one file to edit if your store-transcript / store-summary endpoints expect different field names. ***
"""
from __future__ import annotations

from datetime import datetime, timezone

from src.summarization.schemas import ClinicalSummary


def build_transcript_payload(raw: dict, text: str) -> dict:
    return {
        "transcript": text,  # readable text: "[00:12] SPEAKER_0: ..."
        "segments": raw["segments"],  # [{start, end, speaker, text}]
        "language": raw.get("language"),
        "durationSeconds": raw.get("duration_seconds"),
        "provider": raw.get("provider"),
        "model": raw.get("model"),
    }


def build_summary_payload(summary: ClinicalSummary, markdown: str, meta: dict) -> dict:
    return {
        "summary": markdown,  # readable text for display
        "summaryJson": summary.model_dump(),  # structured version (with evidence quotes)
        "metadata": {
            "generatedAt": datetime.now(timezone.utc).isoformat(),
            "model": meta.get("model"),
            "guardrailsPassed": meta.get("guardrails_passed"),
            "urgentFlags": meta.get("urgent_flags", []),
            "aiGenerated": True,
        },
    }
