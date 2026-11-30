"""Input guardrails: off-topic / too-short, prompt injection, unsafe requests. PII masking happens just before
(in the pipeline), so every check here only sees masked text."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.core.config import GuardrailSettings
from src.guardrails.input.injection import detect_injection
from src.guardrails.input.screen import InputClassifier


@dataclass
class InputGuardrailResult:
    blocked: bool = False
    reasons: list[str] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)


class InputGuardrails:
    def __init__(self, settings: GuardrailSettings, classifier: InputClassifier):
        self.s = settings
        self.classifier = classifier

    def run(self, redacted_text: str, word_count: int) -> InputGuardrailResult:
        res = InputGuardrailResult()

        # 1. cheap deterministic checks first (no tokens spent on obviously bad input)
        res.checks["word_count"] = word_count
        if word_count < self.s.min_transcript_words:
            res.blocked = True
            res.reasons.append(f"off_topic_or_too_short: {word_count} words (minimum {self.s.min_transcript_words})")
            return res

        hits = detect_injection(redacted_text)
        res.checks["injection_heuristic_hits"] = len(hits)
        if hits:
            res.reasons.append("prompt_injection_heuristic")
            if self.s.injection_action == "block":
                res.blocked = True
                return res

        # 2. LLM screen on the already-masked text (head + tail keeps token use bounded)
        excerpt = redacted_text if len(redacted_text) <= 8000 else redacted_text[:6000] + "\n[...]\n" + redacted_text[-2000:]
        verdict = self.classifier.classify_input(excerpt)
        res.checks["llm_verdict"] = verdict.model_dump()
        if not verdict.is_clinical_consultation:
            res.blocked = True
            res.reasons.append(f"off_topic: {verdict.reason}")
        if verdict.contains_prompt_injection:
            res.reasons.append("prompt_injection_llm")
            if self.s.injection_action == "block":
                res.blocked = True
        if verdict.unsafe_request:
            res.blocked = True
            res.reasons.append(f"unsafe_request: {verdict.reason}")
        return res
