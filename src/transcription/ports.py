"""What the pipeline needs from audio/speech providers. integrations/media and integrations/stt implement these."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

from src.transcription.models import SttResult


class SttProvider(Protocol):
    name: str
    model: str

    def transcribe(self, audio: Path, language: str | None) -> SttResult:
        """language=None means auto-detect."""
        ...


class AudioExtractor(Protocol):
    def extract_audio(self, video: Path, out: Path) -> Path: ...

    def duration(self, path: Path) -> float: ...
