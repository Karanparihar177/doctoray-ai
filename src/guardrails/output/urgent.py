"""Urgent clinical red flags found in the transcript (reported with the summary)."""
from __future__ import annotations

import re

URGENT_PATTERNS = {
    "suicidal ideation": r"suicid|kill myself|end my life|want to die",
    "self-harm": r"self[- ]harm|harm myself|hurt myself",
    "chest pain": r"chest pain|pain in (?:my )?chest",
    "breathing difficulty": r"can'?t breathe|shortness of breath|difficulty breathing|breathless",
    "stroke symptoms": r"\bstroke\b|face droop|slurred speech",
    "severe bleeding": r"severe bleeding|bleeding heavily|won'?t stop bleeding",
    "loss of consciousness": r"unconscious|passed out|fainted",
    "overdose": r"overdose|took too many",
    "seizure": r"\bseizure|convulsion",
}


def detect_urgent_flags(text: str) -> list[str]:
    return [label for label, pat in URGENT_PATTERNS.items() if re.search(pat, text, re.IGNORECASE)]
