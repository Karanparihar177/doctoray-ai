from typing import Optional, TypedDict


class PipelineState(TypedDict, total=False):
    """LangGraph state. The RAW transcript is deliberately kept out of it (only a file path is passed around), so
    nothing unmasked flows through the graph into LangSmith traces; only PII-redacted text does."""

    appointment_id: str
    video_urls: list[str]
    video_paths: list
    audio_paths: list
    audio_durations: list
    audio_seconds: float
    raw_transcript_path: str
    stt_language: Optional[str]
    transcript_saved: bool
    segments_redacted: list
    transcript_redacted: str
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
