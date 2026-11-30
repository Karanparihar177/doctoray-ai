"""Summarization: the ClinicalSummary contract, its prompt, the service that produces it and Markdown rendering."""
from src.summarization.render import render_markdown
from src.summarization.schemas import ClinicalSummary, MedicationItem, Speaker, SummaryItem
from src.summarization.service import SummarizationService, Summarizer, SummaryResult

__all__ = ["render_markdown", "ClinicalSummary", "MedicationItem", "Speaker", "SummaryItem", "SummarizationService",
           "Summarizer", "SummaryResult"]
