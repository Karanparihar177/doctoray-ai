"""PII detection and masking. Runs BEFORE any text is sent to an external LLM or to LangSmith.

Layer 1 (always): regex for structured identifiers (Aadhaar, PAN, phone, email, card numbers).
Layer 2 (PII_ENGINE=presidio): Microsoft Presidio + spaCy NER for names and other entities across configured languages.
Masking is best-effort: NER can miss names in code-mixed speech. Reviewers see the redacted text.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

REGEX_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("IN_AADHAAR", re.compile(r"(?<!\d)[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")),
    ("IN_PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("EMAIL_ADDRESS", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("PHONE_NUMBER", re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:[6-9]\d{4}[\s-]?\d{5}|\d{3}[\s-]\d{3}[\s-]\d{4})(?!\d)")),
    ("CREDIT_CARD", re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")),
]
PRESIDIO_ENTITIES = ["PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS", "CREDIT_CARD", "IP_ADDRESS", "URL",
                     "IN_AADHAAR", "IN_PAN", "IN_PASSPORT", "IN_VOTER", "IN_VEHICLE_REGISTRATION", "MEDICAL_LICENSE"]
DEFAULT_SPACY_MODELS: dict[str, str] = {"en": "en_core_web_sm", "ar": "en_core_web_sm"}


def _normalize_languages(language: str | Sequence[str]) -> list[str]:
    if isinstance(language, str):
        langs = [part.strip() for part in language.split(",") if part.strip()]
    else:
        langs = [str(part).strip() for part in language if str(part).strip()]
    return list(dict.fromkeys(langs)) or ["en"]


def regex_redact(text: str) -> tuple[str, Counter]:
    counts: Counter = Counter()
    for entity, pattern in REGEX_PATTERNS:
        text, n = pattern.subn(f"<{entity}>", text)
        if n:
            counts[entity] += n
    return text, counts


class PiiRedactor:
    def __init__(
        self,
        engine: str = "presidio",
        language: str | Sequence[str] = ("en", "ar"),
        score_threshold: float = 0.6,
        spacy_models: dict[str, str] | None = None,
    ):
        self.engine = engine
        self.languages = _normalize_languages(language)
        self.language = self.languages[0]
        self.threshold = score_threshold
        self.spacy_models = {**DEFAULT_SPACY_MODELS, **(spacy_models or {})}
        self._analyzer = None
        self._entities_by_lang: dict[str, list[str]] = {}

    def _load_presidio(self) -> None:
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        models = [
            {"lang_code": lang, "model_name": self.spacy_models.get(lang, "en_core_web_sm")}
            for lang in self.languages
        ]
        nlp = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": models,
        }).create_engine()
        self._analyzer = AnalyzerEngine(nlp_engine=nlp, supported_languages=self.languages)
        self._entities_by_lang = {
            lang: [e for e in PRESIDIO_ENTITIES if e in set(self._analyzer.get_supported_entities(language=lang))]
            for lang in self.languages
        }

    def redact(self, text: str) -> tuple[str, dict[str, int]]:
        text, counts = regex_redact(text)
        if self.engine == "presidio" and text.strip():
            if self._analyzer is None:
                self._load_presidio()
            results = []
            for lang in self.languages:
                entities = self._entities_by_lang.get(lang, [])
                if entities:
                    results.extend(
                        self._analyzer.analyze(
                            text=text,
                            language=lang,
                            entities=entities,
                            score_threshold=self.threshold,
                        )
                    )
            # Replace right-to-left so earlier offsets stay valid; skip spans overlapping an earlier mask.
            last_start = len(text) + 1
            for r in sorted(results, key=lambda r: (r.start, -r.end), reverse=True):
                if r.end > last_start:
                    continue
                text = text[: r.start] + f"<{r.entity_type}>" + text[r.end:]
                counts[r.entity_type] += 1
                last_start = r.start
        return text, dict(counts)
