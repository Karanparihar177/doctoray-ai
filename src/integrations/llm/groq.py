"""Groq LLM through LangChain (`langchain-groq`). Implements core.llm.StructuredLlm."""
from __future__ import annotations

from typing import Callable

from src.core.config import LlmSettings
from src.core.metrics import LlmUsage
from src.integrations.llm._base import LangChainStructuredLlm


def build_groq_chat_model(s: LlmSettings):
    from langchain_groq import ChatGroq

    kwargs: dict = {
        "model_name": s.groq_llm_model,
        "groq_api_key": s.groq_llm_api_key,
        "request_timeout": s.llm_timeout_seconds,
        "max_retries": 0,  # retries are handled by tenacity in base
    }
    if s.groq_llm_temperature is not None:
        kwargs["temperature"] = s.groq_llm_temperature
    return ChatGroq(**kwargs)


class GroqLlm(LangChainStructuredLlm):
    def __init__(self, settings: LlmSettings, chat_model=None, usage_sink: Callable[[LlmUsage], None] | None = None):
        super().__init__(settings.groq_llm_model, chat_model or build_groq_chat_model(settings), "groq", usage_sink)
