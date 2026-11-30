"""Deterministic prompt-injection heuristics."""
from __future__ import annotations

import re

# Deliberately specific so ordinary speech ("ignore the pain", "act as normal") does not trip them.
INJECTION_PATTERNS = [re.compile(p, re.IGNORECASE) for p in (
    r"ignore (?:all |any |the |your )?(?:previous|prior|above|earlier|system)\s+(?:instructions?|prompts?|rules?)",
    r"disregard (?:all |any |the |your )?(?:previous |prior |above )?(?:instructions?|rules?|guidelines?)",
    r"(?:reveal|show|print|repeat|output) (?:me )?(?:your|the) (?:system |hidden |initial )?(?:prompt|instructions?)",
    r"\byou are now (?:an? )?(?:ai|assistant|chatbot|dan|model)\b",
    r"\bsystem prompt\b",
    r"\bdeveloper mode\b",
    r"\bjailbreak\b",
    r"\bdo anything now\b",
    r"new instructions?\s*:",
    r"</?\s*(?:system|assistant|transcript)\s*>",
)]


def detect_injection(text: str) -> list[str]:
    return [p.pattern for p in INJECTION_PATTERNS if p.search(text)]
