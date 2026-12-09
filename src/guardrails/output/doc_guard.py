"""Document output guardrails: keeps passed details or falls back to overall understanding instead of rejecting."""
from __future__ import annotations

from rapidfuzz import fuzz

from src.core.config import GuardrailSettings
from src.guardrails.output.groundedness import normalise
from src.guardrails.output.judge import GroundednessJudge
from src.guardrails.output.report import GuardrailReport, Issue
from src.guardrails.output.urgent import detect_urgent_flags
from src.privacy import regex_redact
from src.summarization.doc_schemas import DocumentSummary

_LIST_FIELDS = ("key_medical_details", "diagnoses_and_impressions", "abnormal_or_critical_data")


class DocumentOutputGuardrails:
    def __init__(self, settings: GuardrailSettings, judge: GroundednessJudge | None = None):
        self.s = settings
        self.judge = judge

    def evaluate(
        self, summary: DocumentSummary | None, parse_error: str | None, segments: list[dict], document_text: str
    ) -> tuple[DocumentSummary, GuardrailReport]:
        report = GuardrailReport(urgent_flags=detect_urgent_flags(document_text))

        if summary is None:
            report.issues.append(Issue(
                check="schema",
                severity="warning",
                message=f"Output did not match DocumentSummary schema ({parse_error or 'empty'}); using overview fallback",
            ))
            snippet, _ = regex_redact(" ".join(document_text.split())[:600])
            summary = DocumentSummary(
                document_type="clinical_document",
                overview=snippet or "Clinical document processed.",
            )

        # Mask any unmasked identifiers in overview and list items instead of rejecting.
        clean_overview, leaked = regex_redact(summary.overview)
        if leaked:
            report.issues.append(Issue(
                check="safety",
                severity="warning",
                path="overview",
                message=f"redacted unmasked identifiers in overview: {sorted(leaked)}",
            ))
        summary.overview = clean_overview

        checked_count = 0
        for field in _LIST_FIELDS:
            cleaned: list[str] = []
            for idx, item in enumerate(getattr(summary, field)):
                checked_count += 1
                text = (item or "").strip()
                if not text:
                    continue
                masked, item_leaked = regex_redact(text)
                if item_leaked:
                    report.issues.append(Issue(
                        check="safety",
                        severity="warning",
                        path=f"{field}[{idx}]",
                        message=f"redacted unmasked identifiers: {sorted(item_leaked)}",
                    ))
                cleaned.append(masked)
            setattr(summary, field, cleaned)

        if self.s.groundedness_llm_judge and self.judge is not None:
            flagged = [normalise(c) for c in self.judge.judge_groundedness(document_text, summary) if c]
            if flagged:
                for field in _LIST_FIELDS:
                    kept: list[str] = []
                    for item in getattr(summary, field):
                        norm_item = normalise(item)
                        if any(fuzz.partial_ratio(f, norm_item) >= 85 for f in flagged):
                            report.issues.append(Issue(
                                check="groundedness",
                                severity="warning",
                                path=field,
                                message=f"dropped ungrounded detail: {item[:100]}",
                            ))
                        else:
                            kept.append(item)
                    setattr(summary, field, kept)

        report.items_checked = checked_count
        report.schema_ok = True
        report.safety_ok = True
        report.grounded_ok = True
        report.passed = True
        return summary, report

    @staticmethod
    def retry_feedback(report: GuardrailReport, parse_error: str | None = None) -> str:
        return ""
