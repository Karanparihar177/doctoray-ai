"""Everything the pipeline depends on, as interfaces. pipeline/container.py supplies the real implementations;
tests supply fakes."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from src.core.config import AppSettings
from src.core.metrics import RunMetrics
from src.guardrails import InputGuardrails, OutputGuardrails
from src.privacy import PiiRedactor
from src.summarization import ClinicalSummary, DocumentSummary, Summarizer
from src.transcription import AudioExtractor, SttProvider


class AppointmentApi(Protocol):
    """Source of video references and destination for results (the Node.js backend)."""

    def get_video_refs(self, appointment_id: str) -> list[str]: ...

    def save_transcript(
        self,
        appointment_id: str,
        transcript: dict,
        text: str,
        status: int = 1,
        error_message: str | None = None,
        error: dict | None = None,
    ) -> None: ...

    def save_summary(
        self,
        appointment_id: str,
        summary: ClinicalSummary | None,
        markdown: str,
        meta: dict,
        status: int = 1,
        error_message: str | None = None,
        error: dict | None = None,
    ) -> None: ...


class DocumentApi(Protocol):
    """Source of document references and destination for document summaries."""

    def get_document_refs(self, document_id: str) -> list[str]: ...

    def save_document_summary(
        self,
        document_id: str,
        summary: DocumentSummary | None,
        markdown: str,
        meta: dict,
        status: int = 1,
        error_message: str | None = None,
        error: dict | None = None,
    ) -> None: ...


class VideoFetcher(Protocol):
    def download(self, ref: str, dest_dir: Path, stem: str) -> Path: ...


class ArtifactStore(Protocol):
    """Local copy of outputs; returns the written path, or None when disabled."""

    def write(self, appointment_id: str, name: str, data: dict) -> str | None: ...


@dataclass
class Deps:
    settings: AppSettings
    backend: AppointmentApi
    downloader: VideoFetcher
    media: AudioExtractor
    stt: SttProvider
    llm: Summarizer
    pii: PiiRedactor
    input_guard: InputGuardrails
    output_guard: OutputGuardrails
    metrics: RunMetrics
    local: ArtifactStore
    workdir: Path
