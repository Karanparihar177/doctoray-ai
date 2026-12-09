"""Simple Pydantic contract for the structured document summary."""
from __future__ import annotations

from pydantic import BaseModel, Field


class DocumentSummary(BaseModel):
    document_type: str = Field(
        default="clinical_document",
        description="Type of document (e.g. lab_report, prescription, discharge_summary, imaging_report, clinical_note).",
    )
    overview: str = Field(description="2-4 sentence neutral overview / overall understanding of the document.")
    key_medical_details: list[str] = Field(
        default_factory=list,
        description="Key clinical facts, test results, measurements, vitals, or medications stated in the document.",
    )
    diagnoses_and_impressions: list[str] = Field(
        default_factory=list,
        description="Diagnoses or clinical impressions explicitly stated in the document.",
    )
    abnormal_or_critical_data: list[str] = Field(
        default_factory=list,
        description="Out-of-range, abnormal, or critical values/findings noted in the document.",
    )
    language: str = Field(default="en", description="Main language of the document.")
