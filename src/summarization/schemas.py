"""Pydantic contract for the structured clinical summary the LLM returns."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Speaker = Literal["doctor", "patient", "other", "unknown"]


class SummaryItem(BaseModel):
    text: str = Field(description="One concise statement, written in the summary language.")
    speaker: Speaker = Field(default="unknown", description="Who said it.")
    evidence_quote: str | None = Field(
        default=None, description="EXACT contiguous excerpt (max 25 words) copied from the transcript that supports this item."
    )
    verified: bool | None = Field(default=None, description="Set by the system. Always leave null.")


class MedicationItem(BaseModel):
    name: str = Field(description="Medication name exactly as spoken.")
    instruction: str | None = Field(default=None, description="Dose / frequency / duration ONLY if spoken, else null.")
    evidence_quote: str | None = Field(default=None, description="EXACT excerpt (max 25 words) from the transcript.")
    verified: bool | None = Field(default=None, description="Set by the system. Always leave null.")


class ClinicalSummary(BaseModel):
    overview: str = Field(description="2-4 sentence neutral overview of the consultation.")
    chief_complaint: str | None = Field(default=None, description="Main reason for the visit, if stated.")
    symptoms_and_history: list[SummaryItem] = Field(default_factory=list)
    examination_and_findings: list[SummaryItem] = Field(default_factory=list)
    assessment_discussed: list[SummaryItem] = Field(default_factory=list, description="Diagnoses/impressions the doctor stated.")
    medications: list[MedicationItem] = Field(default_factory=list)
    advice_and_instructions: list[SummaryItem] = Field(default_factory=list, description="Advice given by the doctor.")
    follow_up: list[SummaryItem] = Field(default_factory=list)
    unclear_or_missing: list[str] = Field(default_factory=list, description="Ambiguous, inaudible or contradictory points.")
    language: str = Field(default="en", description="Main language spoken in the consultation.")
