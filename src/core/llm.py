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
    import re
    # Case-insensitive escape of any closing </transcript...> variant so attackers cannot break out of the data tag.
    sanitised = re.sub(r"</\s*transcript", "</ transcript", text, flags=re.IGNORECASE)
    return "<transcript>\n" + sanitised + "\n</transcript>"
