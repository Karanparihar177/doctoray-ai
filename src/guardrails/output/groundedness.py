"""Groundedness / hallucination checks: every item must quote the transcript, medications must have been spoken."""
from __future__ import annotations

import re
from typing import Iterator

from rapidfuzz import fuzz

from src.core.config import GuardrailSettings
from src.guardrails.output.report import GuardrailReport, Issue
from src.summarization.schemas import ClinicalSummary, MedicationItem, SummaryItem


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:[.,]\d+)?", text))


def iter_items(summary: ClinicalSummary) -> Iterator[tuple[str, SummaryItem | MedicationItem]]:
    for section in ("symptoms_and_history", "examination_and_findings", "assessment_discussed",
                    "advice_and_instructions", "follow_up", "medications"):
        for i, item in enumerate(getattr(summary, section)):
            yield f"{section}[{i}]", item


def summary_texts(summary: ClinicalSummary) -> list[str]:
    """The free-text statements of a summary (overview, complaint, item texts)."""
    return [summary.overview, summary.chief_complaint or ""] + [
        i.text for _, i in iter_items(summary) if isinstance(i, SummaryItem)]


def check_groundedness(summary: ClinicalSummary, segments: list[dict], s: GuardrailSettings,
                       report: GuardrailReport) -> None:
    """Marks every item's `verified` flag and appends issues to the report."""
    haystack = normalise(" ".join(seg["text"] for seg in segments))
    hay_numbers = numbers(haystack)

    # every item must quote the transcript
    items = list(iter_items(summary))
    report.items_checked = len(items)
    unverified = 0
    for path, item in items:
        quote = normalise(item.evidence_quote)
        ok = len(quote) >= 6 and (quote in haystack or fuzz.partial_ratio(quote, haystack) >= s.groundedness_threshold)
        item.verified = ok
        if not ok:
            unverified += 1
            label = item.name if isinstance(item, MedicationItem) else item.text
            report.issues.append(Issue(check="groundedness", severity="warning", path=path,
                                       message=f"evidence quote not found in transcript for '{label[:80]}'"))
    report.ungrounded_ratio = round(unverified / len(items), 3) if items else 0.0

    # medications are high-risk: the drug name itself must appear in the transcript
    for i, med in enumerate(summary.medications):
        name = normalise(med.name)
        if not name or not (name in haystack or fuzz.partial_ratio(name, haystack) >= 90):
            report.issues.append(Issue(check="groundedness", severity="error", path=f"medications[{i}]",
                                       message=f"medication '{med.name}' was never mentioned in the transcript"))
        elif med.instruction and not numbers(med.instruction) <= hay_numbers:
            report.issues.append(Issue(check="groundedness", severity="warning", path=f"medications[{i}]",
                                       message=f"dose details '{med.instruction}' contain numbers not found in the transcript"))

    stray = sorted(numbers(" ".join(summary_texts(summary))) - hay_numbers)
    if stray:
        report.issues.append(Issue(check="groundedness", severity="warning",
                                   message=f"numbers in the summary that are not in the transcript: {stray[:8]}"))

    if report.ungrounded_ratio > s.max_ungrounded_ratio:
        report.issues.append(Issue(check="groundedness", severity="error",
                                   message=f"{unverified}/{len(items)} items lack a verifiable evidence quote"))
