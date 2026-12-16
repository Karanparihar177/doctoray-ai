"""ClinicalSummary -> readable Markdown text for the backend / UI."""
from __future__ import annotations

from src.summarization.schemas import ClinicalSummary


def render_markdown(s: ClinicalSummary) -> str:
    out = ["# Overview", s.overview]
    if s.chief_complaint:
        out += ["", "## Chief complaint", s.chief_complaint]
    sections = [("Symptoms and history", s.symptoms_and_history), ("Examination and findings", s.examination_and_findings),
                ("Assessment discussed", s.assessment_discussed), ("Advice and instructions", s.advice_and_instructions),
                ("Follow-up", s.follow_up)]
    for title, items in sections:
        if items:
            out += ["", f"## {title}"] + [f"- {i.text}" for i in items]
    if s.medications:
        out += ["", "## Medications discussed"]
        out += [f"- {m.name}" + (f": {m.instruction}" if m.instruction else "") for m in s.medications]
    if s.unclear_or_missing:
        out += ["", "## Unclear or missing"] + [f"- {u}" for u in s.unclear_or_missing]
    # out += ["", "_AI-generated summary of the consultation transcript._"]
    return "\n".join(out)
