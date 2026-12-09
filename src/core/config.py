"""All configuration comes from environment variables (or a .env file).

Settings are grouped into one section per module, and each module receives only its own section. The environment
variable names are unchanged, so an existing .env keeps working.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Populates os.environ so LangSmith (which reads LANGSMITH_* from the environment) sees the .env values too.
load_dotenv()


class _Section(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)


class BackendSettings(_Section):
    """Existing Node.js backend. Env names: BACKEND_BASE_URL, BACKEND_API_TOKEN, ..."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_prefix="BACKEND_")

    base_url: str = ""  # e.g. https://api.yourapp.com/api/v1
    api_token: str = ""
    auth_header: str = "Authorization"
    auth_scheme: str = "Bearer"  # set to "" to send the raw token (e.g. for an x-api-key header)
    videos_path: str = "/appointments/get-appointment-recordings/{appointment_id}"
    transcript_path: str = "/appointments/save-appointment-transcript/{appointment_id}"
    transcript_method: Literal["POST", "PUT", "PATCH"] = "PATCH"
    summary_path: str = "/appointments/save-appointment-summary/{appointment_id}"
    summary_method: Literal["POST", "PUT", "PATCH"] = "PATCH"
    documents_path: str = "/documents/get-document-files/{document_id}"
    document_summary_path: str = "/documents/save-document-summary/{document_id}"
    document_summary_method: Literal["POST", "PUT", "PATCH"] = "PATCH"
    timeout_seconds: float = 60.0


class StorageSettings(_Section):
    """S3 (videos) and local folders. AWS credentials come from the standard AWS chain (env vars, profile, IAM role)."""

    aws_region: str = ""
    s3_bucket: str = "doctoray-s3"  # only needed if the backend returns bare keys like "recordings/42/call.mp4"
    work_dir: str = "./work"  # temporary video/audio, deleted after every run
    output_dir: str = "./result"  # local copy of transcript / summary / run report
    save_local_copy: bool = True


class MediaSettings(_Section):
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    audio_sample_rate: int = 16000
    audio_format: Literal["flac", "wav", "mp3", "opus"] = "opus"  # opus = mono 64 kbps, ~4x smaller than flac


class SttSettings(_Section):
    deepgram_api_key: str = ""
    deepgram_model: str = "nova-3"
    stt_language: str = "auto"  # auto | en | hi | multi ... (see Deepgram docs for your model)
    deepgram_price_per_hour: float = 0.0  # USD, for cost reporting only

    # Groq Whisper (first fallback STT when Deepgram fails)
    groq_api_key: str = ""
    groq_model: str = "whisper-large-v3-turbo"  # whisper-large-v3-turbo | whisper-large-v3
    groq_timeout_seconds: float = 300.0
    groq_price_per_hour: float = 0.0  # USD, for cost reporting only

    # Sarvam Saaras AI (final fallback STT when Deepgram & Groq fail)
    sarvam_api_key: str = ""
    sarvam_model: str = "saaras:v4"  # saaras:v3 | saaras:v4
    sarvam_mode: str = "transcribe"  # transcribe | translate | verbatim | translit | codemix
    sarvam_with_diarization: bool = True
    sarvam_num_speakers: int | None = None
    sarvam_poll_interval_seconds: float = 3.0
    sarvam_timeout_seconds: float = 900.0
    sarvam_price_per_hour: float = 0.0  # USD, for cost reporting only


class LlmSettings(_Section):
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_temperature: float | None = None  # leave unset: Gemini 3.x works best at its default
    llm_timeout_seconds: float = 120.0
    summary_language: str = "English"
    gemini_price_input_per_m: float = 0.3  # USD per million tokens, for cost reporting only
    gemini_price_output_per_m: float = 2.5

    # Groq LLM (fallback when Gemini fails; uses GROQ_LLM_API_KEY or falls back to GROQ_API_KEY)
    groq_llm_api_key: str = Field(default="", validation_alias=AliasChoices("GROQ_LLM_API_KEY", "GROQ_API_KEY"))
    groq_llm_model: str = "openai/gpt-oss-120b"
    groq_llm_temperature: float | None = None
    groq_llm_price_input_per_m: float = 0.33
    groq_llm_price_output_per_m: float = 0.71


class PrivacySettings(_Section):
    pii_engine: Literal["presidio", "regex"] = "regex"
    pii_languages: str = "en,ar"  # comma-separated Presidio languages
    pii_score_threshold: float = 0.6


class GuardrailSettings(_Section):
    min_transcript_words: int = 30
    min_document_words: int = 10
    injection_action: Literal["block", "flag"] = "flag"
    groundedness_threshold: int = 85  # rapidfuzz partial_ratio, 0-100
    max_ungrounded_ratio: float = 0.50
    groundedness_llm_judge: bool = False
    max_summary_attempts: int = 2
    # No clinician review step: what happens if the summary still fails output guardrails after the retry?
    #   skip = do NOT store it (safest; exit code 3, draft kept in the local output folder)
    #   save = store it anyway, flagged with guardrailsPassed=false in the metadata
    on_output_guardrail_failure: Literal["skip", "save"] = "skip"


class ServerSettings(_Section):
    """HTTP server entrypoint (src/cli/server.py)."""

    max_concurrent: int = 2
    summarizer_api_key: str = ""


class AppSettings(_Section):
    log_level: str = "INFO"
    backend: BackendSettings = Field(default_factory=BackendSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    media: MediaSettings = Field(default_factory=MediaSettings)
    stt: SttSettings = Field(default_factory=SttSettings)
    llm: LlmSettings = Field(default_factory=LlmSettings)
    privacy: PrivacySettings = Field(default_factory=PrivacySettings)
    guardrails: GuardrailSettings = Field(default_factory=GuardrailSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)

    def validate_runtime(self) -> None:
        problems = []
        if not self.backend.base_url:
            problems.append("BACKEND_BASE_URL is required")
        if not self.stt.deepgram_api_key and not self.stt.groq_api_key and not self.stt.sarvam_api_key:
            problems.append("DEEPGRAM_API_KEY, GROQ_API_KEY, or SARVAM_API_KEY is required")
        if not self.llm.gemini_api_key and not self.llm.groq_llm_api_key:
            problems.append("GEMINI_API_KEY or GROQ_API_KEY is required")
        if problems:
            raise RuntimeError("Invalid configuration:\n - " + "\n - ".join(problems))

    def validate_document_runtime(self, *, require_backend: bool = False) -> None:
        problems = []
        if require_backend and not self.backend.base_url:
            problems.append("BACKEND_BASE_URL is required")
        if not self.llm.gemini_api_key and not self.llm.groq_llm_api_key:
            problems.append("GEMINI_API_KEY or GROQ_API_KEY is required")
        if problems:
            raise RuntimeError("Invalid configuration:\n - " + "\n - ".join(problems))


@lru_cache
def get_settings() -> AppSettings:
    return AppSettings()
