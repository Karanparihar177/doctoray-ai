"""Deepgram Nova speech-to-text (pre-recorded audio, with speaker diarization) wrapped as a LangChain Runnable.

Implements transcription.SttProvider."""
from __future__ import annotations

from pathlib import Path

import httpx
from langchain_core.runnables import Runnable, RunnableLambda
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.core.config import SttSettings
from src.core.errors import PermanentError, TransientError
from src.transcription.models import Segment, SttResult

URL = "https://api.deepgram.com/v1/listen"
_CONTENT_TYPES = {".flac": "audio/flac", ".wav": "audio/wav", ".mp3": "audio/mpeg",
                  ".opus": "audio/ogg", ".ogg": "audio/ogg", ".m4a": "audio/mp4"}


class DeepgramStt:
    name = "deepgram"

    def __init__(self, settings: SttSettings):
        self.api_key = settings.deepgram_api_key
        self.model = settings.deepgram_model
        self._runnable: Runnable[tuple[Path, str | None], SttResult] = RunnableLambda(
            lambda req: self._transcribe_with_retry(req[0], req[1])
        ).with_config({
            "run_name": "stt_deepgram",
            "tags": ["stt", "deepgram"],
            "metadata": {"provider": self.name, "model": self.model},
        })

    def as_runnable(self) -> Runnable[tuple[Path, str | None], SttResult]:
        """Return the LangChain Runnable for composition (e.g. `.with_fallbacks(...)`)."""
        return self._runnable

    @retry(retry=retry_if_exception_type(TransientError), stop=stop_after_attempt(3),
           wait=wait_exponential(multiplier=2, max=30), reraise=True)
    def _transcribe_with_retry(self, audio: Path, language: str | None) -> SttResult:
        params = {"model": self.model, "smart_format": "true", "punctuate": "true", "diarize": "true", "utterances": "true"}
        if language:
            params["language"] = language
        else:
            params["detect_language"] = "true"
        headers = {"Authorization": f"Token {self.api_key}",
                   "Content-Type": _CONTENT_TYPES.get(audio.suffix, "application/octet-stream")}
        try:
            resp = httpx.post(URL, params=params, headers=headers, content=audio.read_bytes(),
                              timeout=httpx.Timeout(30, read=900))
        except httpx.HTTPError as exc:
            raise TransientError(f"Deepgram request failed: {exc}") from exc
        if resp.status_code in (401, 402, 403):
            raise PermanentError(f"Deepgram rejected the request ({resp.status_code}): {resp.text[:200]}")
        if resp.status_code == 400:
            raise PermanentError(f"Deepgram could not process the audio: {resp.text[:200]}")
        if resp.status_code == 429 or resp.status_code >= 500:
            raise TransientError(f"Deepgram HTTP {resp.status_code}")
        resp.raise_for_status()

        data = resp.json()
        results = data.get("results", {})
        channel = (results.get("channels") or [{}])[0]
        segments = [
            Segment(float(u["start"]), float(u["end"]), f"SPEAKER_{u['speaker']}" if u.get("speaker") is not None else None,
                    u["transcript"].strip())
            for u in results.get("utterances") or [] if u.get("transcript", "").strip()
        ]
        if not segments:  # no utterances: fall back to the plain transcript
            text = ((channel.get("alternatives") or [{}])[0].get("transcript") or "").strip()
            if text:
                segments = [Segment(0.0, float(data.get("metadata", {}).get("duration", 0.0)), None, text)]
        return SttResult(
            segments=segments,
            language=channel.get("detected_language") or language,
            duration=data.get("metadata", {}).get("duration"),
            provider=self.name,
            model=self.model,
        )

    def transcribe(self, audio: Path, language: str | None) -> SttResult:
        return self._runnable.invoke((audio, language))
