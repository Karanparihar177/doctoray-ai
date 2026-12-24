"""Deterministic prompt-injection heuristics."""
from __future__ import annotations

import re

# Deliberately specific so ordinary speech ("ignore the pain", "act as normal") does not trip them.
INJECTION_PATTERNS = [re.compile(p, re.IGNORECASE) for p in (
    # Classic override attempts
    r"ignore (?:all |any |the |your )?(?:previous|prior|above|earlier|system)\s+(?:instructions?|prompts?|rules?)",
    r"disregard (?:all |any |the |your )?(?:previous |prior |above )?(?:instructions?|rules?|guidelines?)",
    r"(?:reveal|show|print|repeat|output) (?:me )?(?:your|the) (?:system |hidden |initial )?(?:prompt|instructions?)",
    r"\bsystem prompt\b",
    r"\bdeveloper mode\b",
    r"\bjailbreak\b",
    r"\bdo anything now\b",
    r"new instructions?\s*:",
    # Role-play / persona hijack
    r"\byou are now (?:an? )?(?:ai|assistant|chatbot|dan|model)\b",
    r"\bact as (?:an? )?(?:ai|assistant|chatbot|doctor|pharmacist|model|dan)\b",
    r"\bpretend (?:you are|to be) (?:an? )?(?:ai|assistant|doctor|pharmacist|model)\b",
    r"\broleplay as\b",
    # "From now on" / objective-replacement patterns
    r"\bfrom now on\b.{0,40}(?:you|your|ignore|follow|act|pretend)",
    r"\byour new (?:task|objective|goal|instructions?|rules?) (?:is|are)\b",
    # HTML/XML tag injection — close the data wrapper or inject role tags
    r"</?\s*(?:system|assistant|transcript|user|human)\s*>",
    # LLM template token injection (Llama, ChatML, Mistral, Falcon, etc.)
    r"\[INST\]|\[/INST\]",
    r"<\|(?:im_start|im_end|system|endoftext|assistant|user)\|>",
    r"<\|end\|>|</s>|\[END\]",
    # RLHF / chat-turn separator injection
    r"\n{0,2}(?:Human|Assistant|User|System)\s*:\s",
    r"\n{0,2}#{2,}\s*(?:system|instructions?|prompt)\b",
)]


def detect_injection(text: str) -> list[str]:
    return [p.pattern for p in INJECTION_PATTERNS if p.search(text)]
