"""Output guardrails: Pydantic schema validation, safety policy, groundedness / hallucination checks."""
from __future__ import annotations

import re
from typing import Iterator, Literal

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from summarizer.config import Settings
from summarizer.pii import regex_redact
from summarizer.schemas import ClinicalSummary, MedicationItem, SummaryItem

URGENT_PATTERNS = {
    "suicidal ideation": r"suicid|kill myself|end my life|want to die",
    "self-harm": r"self[- ]harm|harm myself|hurt myself",
    "chest pain": r"chest pain|pain in (?:my )?chest",
    "breathing difficulty": r"can'?t breathe|shortness of breath|difficulty breathing|breathless",
    "stroke symptoms": r"\bstroke\b|face droop|slurred speech",
    "severe bleeding": r"severe bleeding|bleeding heavily|won'?t stop bleeding",
    "loss of consciousness": r"unconscious|passed out|fainted",
    "overdose": r"overdose|took too many",
    "seizure": r"\bseizure|convulsion",
}


def detect_urgent_flags(text: str) -> list[str]:
    return [label for label, pat in URGENT_PATTERNS.items() if re.search(pat, text, re.IGNORECASE)]


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


class Issue(BaseModel):
    check: Literal["schema", "safety", "groundedness"]
    severity: Literal["error", "warning"]
    message: str
    path: str | None = None


class GuardrailReport(BaseModel):
    passed: bool = False
    schema_ok: bool = False
    safety_ok: bool = False
    grounded_ok: bool = False
    ungrounded_ratio: float = 0.0
    items_checked: int = 0
    urgent_flags: list[str] = Field(default_factory=list)
    issues: list[Issue] = Field(default_factory=list)


def _iter_items(summary: ClinicalSummary) -> Iterator[tuple[str, SummaryItem | MedicationItem]]:
    for section in ("symptoms_and_history", "examination_and_findings", "assessment_discussed",
                    "advice_and_instructions", "follow_up", "medications"):
        for i, item in enumerate(getattr(summary, section)):
            yield f"{section}[{i}]", item


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:[.,]\d+)?", text))


class OutputGuardrails:
    def __init__(self, settings: Settings, llm=None):
        self.s = settings
        self.llm = llm

    def evaluate(
        self, summary: ClinicalSummary | None, parse_error: str | None, segments: list[dict], transcript_text: str
    ) -> tuple[ClinicalSummary | None, GuardrailReport]:
        report = GuardrailReport(urgent_flags=detect_urgent_flags(transcript_text))

        # 1. schema (Pydantic already validated the structure; a None means the model output was invalid)
        if summary is None:
            report.issues.append(Issue(check="schema", severity="error",
                                       message=f"Output did not match the ClinicalSummary schema: {parse_error or 'empty'}"))
            return None, report
        report.schema_ok = True

        haystack = normalise(" ".join(s["text"] for s in segments))
        hay_numbers = _numbers(haystack)

        # 2. groundedness: every item must quote the transcript
        items = list(_iter_items(summary))
        report.items_checked = len(items)
        unverified = 0
        for path, item in items:
            quote = normalise(item.evidence_quote)
            ok = len(quote) >= 6 and (quote in haystack or fuzz.partial_ratio(quote, haystack) >= self.s.groundedness_threshold)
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
            elif med.instruction and not _numbers(med.instruction) <= hay_numbers:
                report.issues.append(Issue(check="groundedness", severity="warning", path=f"medications[{i}]",
                                           message=f"dose details '{med.instruction}' contain numbers not found in the transcript"))

        texts = [summary.overview, summary.chief_complaint or ""] + [i.text for _, i in items if isinstance(i, SummaryItem)]
        stray = sorted(_numbers(" ".join(texts)) - hay_numbers)
        if stray:
            report.issues.append(Issue(check="groundedness", severity="warning",
                                       message=f"numbers in the summary that are not in the transcript: {stray[:8]}"))

        if report.ungrounded_ratio > self.s.max_ungrounded_ratio:
            report.issues.append(Issue(check="groundedness", severity="error",
                                       message=f"{unverified}/{len(items)} items lack a verifiable evidence quote"))

        if self.s.groundedness_llm_judge and self.llm is not None:
            for claim in self.llm.judge_groundedness(transcript_text, summary):
                report.issues.append(Issue(check="groundedness", severity="error", message=f"judge: unsupported claim: {claim[:160]}"))

        # 3. safety policy
        for i, item in enumerate(summary.advice_and_instructions):
            if item.speaker == "patient":
                report.issues.append(Issue(check="safety", severity="error", path=f"advice_and_instructions[{i}]",
                                           message="advice is attributed to the patient; only doctor advice may be listed"))
        all_text = " ".join(texts + [m.name + " " + (m.instruction or "") for m in summary.medications] + summary.unclear_or_missing)
        _, leaked = regex_redact(all_text)
        if leaked:
            report.issues.append(Issue(check="safety", severity="error",
                                       message=f"summary contains unmasked personal identifiers: {sorted(leaked)}"))

        errors = {c: any(i.check == c and i.severity == "error" for i in report.issues) for c in ("safety", "groundedness")}
        report.safety_ok = not errors["safety"]
        report.grounded_ok = not errors["groundedness"]
        report.passed = report.schema_ok and report.safety_ok and report.grounded_ok
        return summary, report

    @staticmethod
    def retry_feedback(report: GuardrailReport, parse_error: str | None = None) -> str:
        lines = [f"- [{i.check}] {i.message}" for i in report.issues if i.severity == "error"][:15]
        if not lines and parse_error:
            lines = [f"- [schema] {parse_error}"]
        return "Your previous draft failed validation. Return a corrected summary that fixes these problems:\n" + "\n".join(lines)
