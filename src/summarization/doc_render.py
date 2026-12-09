"""DocumentSummary -> readable Markdown text for the backend / UI."""
from __future__ import annotations

from src.summarization.doc_schemas import DocumentSummary


def render_document_markdown(s: DocumentSummary) -> str:
    out = [f"## Overview ({s.document_type})", s.overview]
    sections = [
        ("Key medical details", s.key_medical_details),
        ("Diagnoses and impressions", s.diagnoses_and_impressions),
        ("Abnormal or critical data", s.abnormal_or_critical_data),
    ]
    for title, items in sections:
        if items:
            out += ["", f"## {title}"] + [f"- {item}" for item in items]
    out += ["", "_AI-generated summary of the clinical document._"]
    return "\n".join(out)
