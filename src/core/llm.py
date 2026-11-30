"""Vendor-neutral LLM port. Domain modules depend on this Protocol; integrations/llm implements it (Gemini today)."""
from __future__ import annotations

from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class StructuredLlm(Protocol):
    model_name: str

    def structured(self, schema: type[T], system: str, user: str, purpose: str) -> tuple[T | None, str | None]:
        """Return (parsed object, None) or (None, parse error)."""
        ...


def wrap_untrusted(text: str) -> str:
    """Put a transcript inside <transcript> tags, so prompts can treat it as data. Prevents tag break-out."""
    return "<transcript>\n" + text.replace("</transcript", "</ transcript") + "\n</transcript>"
