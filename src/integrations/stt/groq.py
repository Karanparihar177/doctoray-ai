"""Groq Whisper speech-to-text wrapped as a LangChain Runnable.

Implements transcription.SttProvider."""
from __future__ import annotations

from pathlib import Path

import httpx
from langchain_core.runnables import Runnable, RunnableLambda
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.core.config import SttSettings
from src.core.errors import PermanentError, TransientError
from src.transcription.models import Segment, SttResult

URL = "https://api.groq.com/openai/v1/audio/transcriptions"
_CONTENT_TYPES = {
    ".flac": "audio/flac",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".webm": "audio/webm",
}


class GroqStt:
    name = "groq"

    def __init__(self, settings: SttSettings):
        self.api_key = settings.groq_api_key
        self.model = settings.groq_model
        self.timeout = settings.groq_timeout_seconds
        self._runnable: Runnable[tuple[Path, str | None], SttResult] = RunnableLambda(
            lambda req: self._transcribe_with_retry(req[0], req[1])
        ).with_config({
            "run_name": "stt_groq",
            "tags": ["stt", "groq"],
            "metadata": {"provider": self.name, "model": self.model},
        })

    def as_runnable(self) -> Runnable[tuple[Path, str | None], SttResult]:
        """Return the LangChain Runnable for composition (e.g. `.with_fallbacks(...)`)."""
        return self._runnable

    @retry(retry=retry_if_exception_type(TransientError), stop=stop_after_attempt(3),
           wait=wait_exponential(multiplier=2, max=30), reraise=True)
    def _transcribe_with_retry(self, audio: Path, language: str | None) -> SttResult:
        data_fields: dict[str, str] = {
            "model": self.model,
            "response_format": "verbose_json",
            "timestamp_granularities[]": "segment",
        }
        if language and language.lower() not in ("auto", "multi", "unknown"):
            data_fields["language"] = language.split("-")[0].lower()

        content_type = _CONTENT_TYPES.get(audio.suffix.lower(), "application/octet-stream")
        headers = {"Authorization": f"Bearer {self.api_key}"}
        files = {"file": (audio.name, audio.read_bytes(), content_type)}
        try:
            resp = httpx.post(
                URL,
                headers=headers,
                data=data_fields,
                files=files,
                timeout=httpx.Timeout(30, read=self.timeout),
            )
        except httpx.HTTPError as exc:
            raise TransientError(f"Groq request failed: {exc}") from exc

        if resp.status_code in (401, 402, 403):
            raise PermanentError(f"Groq rejected the request ({resp.status_code}): {resp.text[:200]}")
        if resp.status_code in (400, 413):
            raise PermanentError(f"Groq could not process the audio ({resp.status_code}): {resp.text[:200]}")
        if resp.status_code == 429 or resp.status_code >= 500:
            raise TransientError(f"Groq HTTP {resp.status_code}")
        resp.raise_for_status()

        payload = resp.json()
        segments = [
            Segment(
                start=float(seg.get("start", 0.0)),
                end=float(seg.get("end", 0.0)),
                speaker=None,
                text=(seg.get("text") or "").strip(),
            )
            for seg in payload.get("segments") or []
            if (seg.get("text") or "").strip()
        ]
        if not segments:
            text = (payload.get("text") or "").strip()
            if text:
                segments = [Segment(0.0, float(payload.get("duration") or 0.0), None, text)]
        return SttResult(
            segments=segments,
            language=payload.get("language") or language,
            duration=payload.get("duration"),
            provider=self.name,
            model=self.model,
        )

    def transcribe(self, audio: Path, language: str | None) -> SttResult:
        return self._runnable.invoke((audio, language))
