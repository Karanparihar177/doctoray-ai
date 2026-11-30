"""All configuration comes from environment variables (or a .env file)."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# Populates os.environ so LangSmith (which reads LANGSMITH_* from the environment) sees the .env values too.
load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    log_level: str = "INFO"

    # --- existing Node.js backend ------------------------------------------------------
    backend_base_url: str = ""  # e.g. https://api.yourapp.com/api/v1
    backend_api_token: str = ""
    backend_auth_header: str = "Authorization"
    backend_auth_scheme: str = "Bearer"  # set to "" to send the raw token (e.g. for an x-api-key header)
    backend_videos_path: str = "/appointments/get-appointment-recordings/{appointment_id}"
    backend_transcript_path: str = "/appointments/save-appointment-transcript/{appointment_id}"
    backend_transcript_method: Literal["POST", "PUT", "PATCH"] = "PATCH"
    backend_summary_path: str = "/appointments/save-appointment-summary/{appointment_id}"
    backend_summary_method: Literal["POST", "PUT", "PATCH"] = "PATCH"
    backend_timeout_seconds: float = 60.0

    # --- AWS S3 (videos). Credentials come from the standard AWS chain (env vars, profile, IAM role) ---
    aws_region: str = ""
    s3_bucket: str = "doctoray-s3"  # only needed if the backend returns bare keys like "recordings/42/call.mp4"

    # --- local files ---------------------------------------------------------------------
    work_dir: str = "./work"  # temporary video/audio, deleted after every run
    output_dir: str = "./output"  # local copy of transcript / summary / run report
    save_local_copy: bool = True

    # --- media -------------------------------------------------------------------------
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    audio_sample_rate: int = 16000
    audio_format: Literal["flac", "wav", "mp3"] = "flac"

    # --- Deepgram ----------------------------------------------------------------------
    deepgram_api_key: str = ""
    deepgram_model: str = "nova-3"
    stt_language: str = "auto"  # auto | en | hi | multi ... (see Deepgram docs for your model)

    # --- Gemini ------------------------------------------------------------------------
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.6-flash"
    gemini_temperature: float | None = None  # leave unset: Gemini 3.x works best at its default
    llm_timeout_seconds: float = 120.0
    summary_language: str = "English"

    # --- guardrails --------------------------------------------------------------------
    pii_engine: Literal["presidio", "regex"] = "presidio"
    pii_score_threshold: float = 0.6
    min_transcript_words: int = 30
    injection_action: Literal["block", "flag"] = "block"
    groundedness_threshold: int = 85  # rapidfuzz partial_ratio, 0-100
    max_ungrounded_ratio: float = 0.10
    groundedness_llm_judge: bool = False
    max_summary_attempts: int = 2
    # No clinician review step: what happens if the summary still fails output guardrails after the retry?
    #   skip = do NOT store it (safest; exit code 3, draft kept in the local output folder)
    #   save = store it anyway, flagged with guardrailsPassed=false in the metadata
    on_output_guardrail_failure: Literal["skip", "save"] = "skip"

    # --- cost tracking (USD). Free tiers cost $0; fill these to see the list-price equivalent -------------
    deepgram_price_per_hour: float = 0.0
    gemini_price_input_per_m: float = 0.0
    gemini_price_output_per_m: float = 0.0

    def validate_runtime(self) -> None:
        problems = []
        if not self.backend_base_url:
            problems.append("BACKEND_BASE_URL is required")
        if not self.deepgram_api_key:
            problems.append("DEEPGRAM_API_KEY is required")
        if not self.gemini_api_key:
            problems.append("GEMINI_API_KEY is required")
        if problems:
            raise RuntimeError("Invalid configuration:\n - " + "\n - ".join(problems))


@lru_cache
def get_settings() -> Settings:
    return Settings()
