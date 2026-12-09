from typing import Optional, TypedDict


class DocumentPipelineState(TypedDict, total=False):
    """LangGraph state for the document summarization service."""

    document_id: str
    document_urls: list[str]
    document_paths: list[str]
    raw_document_path: str
    segments_redacted: list
    text_redacted: str
    pii_counts: dict
    blocked: bool
    block_reasons: list
    summary: Optional[dict]
    parse_error: Optional[str]
    attempt: int
    feedback: Optional[str]
    guardrail_report: dict
    output_passed: bool
    summary_saved: bool
