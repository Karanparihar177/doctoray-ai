"""Summarization: ClinicalSummary & DocumentSummary contracts, prompts, services, and Markdown rendering."""
from src.summarization.doc_render import render_document_markdown
from src.summarization.doc_schemas import DocumentSummary
from src.summarization.doc_service import DocumentSummarizationService, DocumentSummarizer, DocumentSummaryResult
from src.summarization.render import render_markdown
from src.summarization.schemas import ClinicalSummary, MedicationItem, Speaker, SummaryItem
from src.summarization.service import SummarizationService, Summarizer, SummaryResult

__all__ = [
    "ClinicalSummary",
    "DocumentSummarizationService",
    "DocumentSummarizer",
    "DocumentSummary",
    "DocumentSummaryResult",
    "MedicationItem",
    "Speaker",
    "SummarizationService",
    "Summarizer",
    "SummaryItem",
    "SummaryResult",
    "render_document_markdown",
    "render_markdown",
]