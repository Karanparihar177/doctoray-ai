import os

import pytest

os.environ.setdefault("LANGSMITH_TRACING", "false")
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")


@pytest.fixture()
def settings(tmp_path):
    from src.core.config import (
        AppSettings, BackendSettings, GuardrailSettings, LlmSettings, PrivacySettings, StorageSettings, SttSettings,
    )

    return AppSettings(
        backend=BackendSettings(base_url="http://backend.test/api", api_token="tok"),
        storage=StorageSettings(work_dir=str(tmp_path / "work"), output_dir=str(tmp_path / "output")),
        stt=SttSettings(deepgram_api_key="dg", deepgram_price_per_hour=0.26),
        llm=LlmSettings(gemini_api_key="gm", gemini_price_input_per_m=0.3, gemini_price_output_per_m=2.5),
        privacy=PrivacySettings(pii_engine="regex"),
        guardrails=GuardrailSettings(min_transcript_words=20),
    )
