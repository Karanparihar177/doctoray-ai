import os

import pytest

os.environ.setdefault("LANGSMITH_TRACING", "false")
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")


@pytest.fixture()
def settings(tmp_path):
    from summarizer.config import Settings

    return Settings(
        backend_base_url="http://backend.test/api", backend_api_token="tok", deepgram_api_key="dg", gemini_api_key="gm",
        work_dir=str(tmp_path / "work"), output_dir=str(tmp_path / "output"), pii_engine="regex", min_transcript_words=20,
        deepgram_price_per_hour=0.26, gemini_price_input_per_m=0.3, gemini_price_output_per_m=2.5,
    )
