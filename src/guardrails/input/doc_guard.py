"""Document input guardrails: minimum document length, prompt injection, off-topic/unsafe screening."""
from __future__ import annotations

from src.core.config import GuardrailSettings
from src.guardrails.input.doc_screen import DocumentInputClassifier
from src.guardrails.input.guard import InputGuardrailResult
from src.guardrails.input.injection import detect_injection


class DocumentInputGuardrails:
    def __init__(self, settings: GuardrailSettings, classifier: DocumentInputClassifier):
        self.s = settings
        self.classifier = classifier

    def run(self, redacted_text: str, word_count: int) -> InputGuardrailResult:
        res = InputGuardrailResult()

        res.checks["word_count"] = word_count
        if word_count < self.s.min_document_words:
            res.blocked = True
            res.reasons.append(f"document_too_short: {word_count} words (minimum {self.s.min_document_words})")
            return res

        hits = detect_injection(redacted_text)
        res.checks["injection_heuristic_hits"] = len(hits)
        if hits:
            res.reasons.append("prompt_injection_heuristic")
            if self.s.injection_action == "block":
                res.blocked = True
                return res

        excerpt = redacted_text if len(redacted_text) <= 8000 else redacted_text[:6000] + "\n[...]\n" + redacted_text[-2000:]
        verdict = self.classifier.classify_document(excerpt)
        res.checks["llm_verdict"] = verdict.model_dump()
        if not verdict.is_clinical_document:
            res.blocked = True
            res.reasons.append(f"non_clinical_document: {verdict.reason}")
        if verdict.contains_prompt_injection:
            res.reasons.append("prompt_injection_llm")
            if self.s.injection_action == "block":
                res.blocked = True
        if verdict.unsafe_request:
            res.blocked = True
            res.reasons.append(f"unsafe_request: {verdict.reason}")
        return res
