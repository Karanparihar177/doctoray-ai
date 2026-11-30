"""PII detection and masking. Runs BEFORE any text is sent to an external LLM or to LangSmith.

Layer 1 (always): regex for structured identifiers (Aadhaar, PAN, phone, email, card numbers).
Layer 2 (PII_ENGINE=presidio): Microsoft Presidio + spaCy NER for names and other entities.
Masking is best-effort: NER can miss names in code-mixed Hindi/Gujarati speech. Reviewers see the redacted text.
"""
from __future__ import annotations

import re
from collections import Counter

REGEX_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("IN_AADHAAR", re.compile(r"(?<!\d)[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")),
    ("IN_PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("EMAIL_ADDRESS", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("PHONE_NUMBER", re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:[6-9]\d{4}[\s-]?\d{5}|\d{3}[\s-]\d{3}[\s-]\d{4})(?!\d)")),
    ("CREDIT_CARD", re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")),
]
PRESIDIO_ENTITIES = ["PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS", "CREDIT_CARD", "IP_ADDRESS", "URL",
                     "IN_AADHAAR", "IN_PAN", "IN_PASSPORT", "IN_VOTER", "IN_VEHICLE_REGISTRATION", "MEDICAL_LICENSE"]


def regex_redact(text: str) -> tuple[str, Counter]:
    counts: Counter = Counter()
    for entity, pattern in REGEX_PATTERNS:
        text, n = pattern.subn(f"<{entity}>", text)
        if n:
            counts[entity] += n
    return text, counts


class PiiRedactor:
    def __init__(self, engine: str = "presidio", language: str = "en", score_threshold: float = 0.6):
        self.engine = engine
        self.language = language
        self.threshold = score_threshold
        self._analyzer = None
        self._entities: list[str] = []

    def _load_presidio(self) -> None:
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        nlp = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": self.language, "model_name": "en_core_web_sm"}],
        }).create_engine()
        self._analyzer = AnalyzerEngine(nlp_engine=nlp, supported_languages=[self.language])
        supported = set(self._analyzer.get_supported_entities(language=self.language))
        self._entities = [e for e in PRESIDIO_ENTITIES if e in supported]

    def redact(self, text: str) -> tuple[str, dict[str, int]]:
        text, counts = regex_redact(text)
        if self.engine == "presidio" and text.strip():
            if self._analyzer is None:
                self._load_presidio()
            results = self._analyzer.analyze(text=text, language=self.language, entities=self._entities,
                                             score_threshold=self.threshold)
            # Replace right-to-left so earlier offsets stay valid; skip spans overlapping an earlier mask.
            last_start = len(text) + 1
            for r in sorted(results, key=lambda r: (r.start, -r.end), reverse=True):
                if r.end > last_start:
                    continue
                text = text[: r.start] + f"<{r.entity_type}>" + text[r.end:]
                counts[r.entity_type] += 1
                last_start = r.start
        return text, dict(counts)
