"""Output guardrails: Pydantic schema validation, groundedness / hallucination checks, safety policy."""
from __future__ import annotations

from src.core.config import GuardrailSettings
from src.guardrails.output.groundedness import check_groundedness
from src.guardrails.output.judge import GroundednessJudge
from src.guardrails.output.report import GuardrailReport, Issue
from src.guardrails.output.safety import check_safety
from src.guardrails.output.urgent import detect_urgent_flags
from src.summarization.schemas import ClinicalSummary


class OutputGuardrails:
    def __init__(self, settings: GuardrailSettings, judge: GroundednessJudge | None = None):
        self.s = settings
        self.judge = judge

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

        # 2. groundedness: deterministic checks, then the optional LLM judge
        check_groundedness(summary, segments, self.s, report)
        if self.s.groundedness_llm_judge and self.judge is not None:
            for claim in self.judge.judge_groundedness(transcript_text, summary):
                report.issues.append(Issue(check="groundedness", severity="error", message=f"judge: unsupported claim: {claim[:160]}"))

        # 3. safety policy
        check_safety(summary, report)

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
