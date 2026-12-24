"""PII detection and masking. Runs BEFORE any text is sent to an external LLM or to LangSmith.

Layer 1 (always): regex for structured identifiers applicable across countries and regions — passports,
national IDs, driving licenses, phone numbers, email addresses, and payment card numbers.
Layer 2 (PII_ENGINE=presidio): Microsoft Presidio + spaCy NER for names and other entities across
configured languages.
Masking is best-effort: NER can miss names in code-mixed speech. Reviewers see the redacted text.

Regex coverage:
  PASSPORT_NUMBER  — ICAO-standard MRZ alpha-numeric (e.g. A12345678); matches most national passports.
  NATIONAL_ID      — Country-specific civil/national ID formats for GCC and MENA countries, anchored to
                     known lengths and prefixes to avoid matching medical numbers or dosages.
  DRIVING_LICENSE  — Alphanumeric driving license codes (letters + digits, 6–16 chars).
  PHONE_NUMBER     — International E.164 and common regional formats (+971 50 123 4567, 05x, 03x …).
  EMAIL_ADDRESS    — Standard email pattern.
  CREDIT_CARD      — 15–16 digit payment card numbers (Visa, MC, Amex, etc.).
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

REGEX_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # ICAO Machine-Readable Zone passport number: one or two letters followed by 6-9 digits/letters.
    # Covers most national passports (UAE, Saudi, UK, US, EU, GCC …).
    ("PASSPORT_NUMBER", re.compile(
        r"\b[A-Z]{1,2}\d{6,9}\b"
    )),
    # Country-specific national / civil ID numbers — anchored to known formats to avoid
    # false positives on medical measurements, dosages, or record numbers.
    #   UAE Emirates ID: starts with 784, 15 digits total (784-XXXX-XXXXXXX-X)
    #   Saudi national ID: exactly 10 digits starting with 1 or 2
    #   Qatari QID: exactly 11 digits starting with 2 or 3
    #   Egyptian national ID: exactly 14 digits starting with 2 or 3
    #   UK NHS number: exactly 10 digits (nnn-nnn-nnnn or nnn nnn nnnn)
    #   Generic GCC civil number: exactly 12 digits
    ("NATIONAL_ID", re.compile(
        r"(?:"
        r"784[\s-]?\d{4}[\s-]?\d{7}[\s-]?\d"      # UAE Emirates ID
        r"|[12]\d{9}(?!\d)"                          # Saudi (10 digits, starts 1 or 2)
        r"|[23]\d{10}(?!\d)"                         # Qatar QID (11 digits, starts 2 or 3)
        r"|[23]\d{13}(?!\d)"                         # Egyptian national ID (14 digits)
        r"|\d{3}[\s-]\d{3}[\s-]\d{4}(?!\d)"         # UK NHS number
        r"|\d{12}(?!\d)"                             # Generic 12-digit GCC civil number
        r")"
    )),
    # Driving license: 2–4 leading letters + 4–12 digits (UK, UAE, Saudi, most EU formats).
    ("DRIVING_LICENSE", re.compile(
        r"\b[A-Z]{2,4}[\s-]?\d{4,12}\b"
    )),
    # Phone numbers: international (+country code) and common Gulf/MENA regional formats.
    ("PHONE_NUMBER", re.compile(
        r"(?<!\d)(?:\+\d{1,3}[\s-]?)?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,5}(?!\d)"
    )),
    ("EMAIL_ADDRESS", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    # Payment cards: 15–16 digit sequences (with optional spaces or dashes between groups).
    ("CREDIT_CARD", re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")),
]

# Presidio built-in entities — provider-neutral and language-independent.
# IN_* recognisers are excluded; country-specific structured IDs are handled by REGEX_PATTERNS above.
PRESIDIO_ENTITIES = [
    "PERSON",
    "PHONE_NUMBER",
    "EMAIL_ADDRESS",
    "CREDIT_CARD",
    "IP_ADDRESS",
    "URL",
    "PASSPORT",          # Presidio built-in: ICAO passport numbers
    "MEDICAL_LICENSE",
    "DATE_TIME",         # dates of birth or appointment dates that could re-identify a patient
    "LOCATION",          # home address fragments
]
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
