"""Gemini through LangChain. Implements core.llm.StructuredLlm: structured output, retries, token/latency accounting."""
from __future__ import annotations

from typing import Callable

from src.core.config import LlmSettings
from src.core.metrics import LlmUsage
from src.integrations.llm._base import LangChainStructuredLlm


def build_chat_model(s: LlmSettings):
    from langchain_google_genai import ChatGoogleGenerativeAI

    kwargs: dict = {"model": s.gemini_model, "google_api_key": s.gemini_api_key,
                    "timeout": s.llm_timeout_seconds, "max_retries": 0}  # retries are handled by tenacity in base
    if s.gemini_temperature is not None:
        kwargs["temperature"] = s.gemini_temperature
    return ChatGoogleGenerativeAI(**kwargs)


class GeminiLlm(LangChainStructuredLlm):
    def __init__(self, settings: LlmSettings, chat_model=None, usage_sink: Callable[[LlmUsage], None] | None = None):
        super().__init__(settings.gemini_model, chat_model or build_chat_model(settings), "gemini", usage_sink)
