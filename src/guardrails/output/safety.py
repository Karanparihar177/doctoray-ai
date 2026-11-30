"""Safety policy: advice must come from the doctor; no unmasked identifiers in the summary."""
from __future__ import annotations

from src.guardrails.output.groundedness import summary_texts
from src.guardrails.output.report import GuardrailReport, Issue
from src.privacy import regex_redact
from src.summarization.schemas import ClinicalSummary


def check_safety(summary: ClinicalSummary, report: GuardrailReport) -> None:
    for i, item in enumerate(summary.advice_and_instructions):
        if item.speaker == "patient":
            report.issues.append(Issue(check="safety", severity="error", path=f"advice_and_instructions[{i}]",
                                       message="advice is attributed to the patient; only doctor advice may be listed"))
    all_text = " ".join(summary_texts(summary) + [m.name + " " + (m.instruction or "") for m in summary.medications]
                        + summary.unclear_or_missing)
    _, leaked = regex_redact(all_text)
    if leaked:
        report.issues.append(Issue(check="safety", severity="error",
                                   message=f"summary contains unmasked personal identifiers: {sorted(leaked)}"))
