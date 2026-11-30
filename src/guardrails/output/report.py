"""The verdict produced by the output guardrails."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Issue(BaseModel):
    check: Literal["schema", "safety", "groundedness"]
    severity: Literal["error", "warning"]
    message: str
    path: str | None = None


class GuardrailReport(BaseModel):
    passed: bool = False
    schema_ok: bool = False
    safety_ok: bool = False
    grounded_ok: bool = False
    ungrounded_ratio: float = 0.0
    items_checked: int = 0
    urgent_flags: list[str] = Field(default_factory=list)
    issues: list[Issue] = Field(default_factory=list)
