"""Provider-neutral transcript data."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Segment:
    start: float
    end: float
    speaker: str | None
    text: str


@dataclass
class SttResult:
    segments: list[Segment] = field(default_factory=list)
    language: str | None = None
    duration: float | None = None
    provider: str | None = None
    model: str | None = None
