"""Turns a (PII-masked) transcript into a ClinicalSummary through any StructuredLlm."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Protocol

from src.core.llm import StructuredLlm, wrap_untrusted
from src.core.metrics import LlmUsage
from src.summarization.prompts import SUMMARY_SYSTEM
from src.summarization.schemas import ClinicalSummary


@dataclass
class SummaryResult:
    summary: ClinicalSummary | None
    parse_error: str | None = None
    usages: list[LlmUsage] = field(default_factory=list)


class Summarizer(Protocol):
    """What the pipeline needs. SummarizationService is the real one; tests pass fakes."""

    model_name: str

    def summarise(self, transcript_text: str, feedback: str | None = None, hints: dict | None = None) -> SummaryResult: ...


class SummarizationService:
    def __init__(self, llm: StructuredLlm, summary_language: str = "English"):
        self.llm = llm
        self.model_name = llm.model_name
        self.summary_language = summary_language

    def summarise(self, transcript_text: str, feedback: str | None = None, hints: dict | None = None) -> SummaryResult:
        # Gemini Flash has a very large context window, so even multi-hour consultations fit in a single call.
        system = SUMMARY_SYSTEM.replace("{language}", self.summary_language)
        extra = (f"\nContext: {json.dumps(hints)}" if hints else "") + (f"\n\n{feedback}" if feedback else "")
        summary, error = self.llm.structured(ClinicalSummary, system, wrap_untrusted(transcript_text) + extra, "summary")
        return SummaryResult(summary, error)
