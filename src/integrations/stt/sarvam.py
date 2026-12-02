"""Sarvam Saaras AI speech-to-text (batch API with speaker diarization) wrapped as a LangChain Runnable.

Implements transcription.SttProvider."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import httpx
from langchain_core.runnables import Runnable, RunnableLambda
from sarvamai import SarvamAI
from sarvamai.core.api_error import ApiError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.core.config import SttSettings
from src.core.errors import PermanentError, TransientError
from src.transcription.models import Segment, SttResult

_LANGUAGE_MAP = {
    "en": "en-IN",
    "hi": "hi-IN",
    "bn": "bn-IN",
    "kn": "kn-IN",
    "ml": "ml-IN",
    "mr": "mr-IN",
    "or": "od-IN",
    "od": "od-IN",
    "pa": "pa-IN",
    "ta": "ta-IN",
    "te": "te-IN",
    "gu": "gu-IN",
    "as": "as-IN",
    "ur": "ur-IN",
    "ne": "ne-IN",
}

_CODEC_MAP = {
    ".wav": "wav",
    ".mp3": "mp3",
    ".ogg": "ogg",
    ".opus": "opus",
    ".flac": "flac",
    ".m4a": "x-m4a",
    ".mp4": "mp4",
}


def _to_sarvam_language(language: str | None) -> str:
    if not language or language.lower() in ("auto", "multi", "unknown"):
        return "unknown"
    if "-" in language:
        return language
    return _LANGUAGE_MAP.get(language.lower(), language)


def _classify_api_error(exc: ApiError) -> PermanentError | TransientError:
    code = exc.status_code
    if code in (401, 402, 403):
        return PermanentError(f"Sarvam rejected the request ({code}): {str(exc.body)[:200]}")
    if code == 400:
        return PermanentError(f"Sarvam could not process the audio: {str(exc.body)[:200]}")
    if code == 429 or (code is not None and code >= 500):
        return TransientError(f"Sarvam HTTP {code}")
    return PermanentError(f"Sarvam API error ({code}): {str(exc.body)[:200]}")


def _parse_sarvam_output(data: dict[str, Any], requested_language: str | None) -> SttResult:
    entries = (data.get("diarized_transcript") or {}).get("entries") or []
    segments = [
        Segment(
            start=float(entry.get("start_time_seconds", 0.0)),
            end=float(entry.get("end_time_seconds", 0.0)),
            speaker=entry.get("speaker_id") or None,
            text=(entry.get("transcript") or "").strip(),
        )
        for entry in entries
        if (entry.get("transcript") or "").strip()
    ]
    if not segments:
        text = (data.get("transcript") or "").strip()
        if text:
            segments = [Segment(0.0, 0.0, None, text)]
    detected_language = data.get("language_code") or requested_language
    return SttResult(
        segments=segments,
        language=detected_language,
        duration=None,
        provider="sarvam",
        model=None,
    )


class SarvamStt:
    name = "sarvam"

    def __init__(self, settings: SttSettings, client: SarvamAI | None = None):
        self.api_key = settings.sarvam_api_key
        self.model = settings.sarvam_model
        self.mode = settings.sarvam_mode
        self.with_diarization = settings.sarvam_with_diarization
        self.num_speakers = settings.sarvam_num_speakers
        self.poll_interval = settings.sarvam_poll_interval_seconds
        self.timeout = settings.sarvam_timeout_seconds
        self._client = client
        self._runnable: Runnable[tuple[Path, str | None], SttResult] = RunnableLambda(
            lambda req: self._transcribe_with_retry(req[0], req[1])
        ).with_config({
            "run_name": "stt_sarvam",
            "tags": ["stt", "sarvam"],
            "metadata": {"provider": self.name, "model": self.model},
        })

    def as_runnable(self) -> Runnable[tuple[Path, str | None], SttResult]:
        """Return the LangChain Runnable for composition (e.g. `.with_fallbacks(...)`)."""
        return self._runnable

    def _get_client(self) -> SarvamAI:
        if self._client is None:
            self._client = SarvamAI(api_subscription_key=self.api_key)
        return self._client

    @retry(retry=retry_if_exception_type(TransientError), stop=stop_after_attempt(3),
           wait=wait_exponential(multiplier=2, max=30), reraise=True)
    def _transcribe_with_retry(self, audio: Path, language: str | None) -> SttResult:
        client = self._get_client()
        lang_code = _to_sarvam_language(language)
        codec = _CODEC_MAP.get(audio.suffix.lower())
        try:
            job_kwargs: dict[str, Any] = {
                "model": self.model,
                "mode": self.mode,
                "with_diarization": self.with_diarization,
                "with_timestamps": True,
                "timestamp_granularity": "segment",
                "language_code": lang_code,
            }
            if self.num_speakers is not None:
                job_kwargs["num_speakers"] = self.num_speakers
            if codec is not None:
                job_kwargs["input_audio_codec"] = codec

            job = client.speech_to_text_job.create_job(**job_kwargs)
            job.upload_files(file_paths=[str(audio)])
            job.start()
            status = job.wait_until_complete(
                poll_interval=int(max(1, self.poll_interval)),
                timeout=int(max(10, self.timeout)),
            )
            if status.job_state.lower() == "failed":
                file_results = job.get_file_results()
                failed = file_results.get("failed") or []
                reason = failed[0].get("error_message") if failed else "unknown job failure"
                raise PermanentError(f"Sarvam batch job failed: {reason}")

            with tempfile.TemporaryDirectory() as tmp_dir:
                job.download_outputs(output_dir=tmp_dir)
                out_files = sorted(Path(tmp_dir).glob("*.json"))
                if not out_files:
                    raise PermanentError("Sarvam batch job produced no output JSON")
                data = json.loads(out_files[0].read_text(encoding="utf-8"))
        except ApiError as exc:
            raise _classify_api_error(exc) from exc
        except (httpx.HTTPError, TimeoutError) as exc:
            raise TransientError(f"Sarvam request failed: {exc}") from exc

        result = _parse_sarvam_output(data, language)
        result.model = self.model
        return result

    def transcribe(self, audio: Path, language: str | None) -> SttResult:
        return self._runnable.invoke((audio, language))
