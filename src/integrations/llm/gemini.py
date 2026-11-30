"""Gemini through LangChain. Implements core.llm.StructuredLlm: structured output, retries, token/latency accounting.

To use another model provider, add a sibling adapter with the same `structured()` method and wire it in
pipeline/container.py. No domain module changes."""
from __future__ import annotations

import logging
import time
from typing import Callable, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from src.core.config import LlmSettings
from src.core.metrics import LlmUsage

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def build_chat_model(s: LlmSettings):
    from langchain_google_genai import ChatGoogleGenerativeAI

    kwargs: dict = {"model": s.gemini_model, "google_api_key": s.gemini_api_key,
                    "timeout": s.llm_timeout_seconds, "max_retries": 0}  # retries are handled by tenacity below
    if s.gemini_temperature is not None:
        kwargs["temperature"] = s.gemini_temperature
    return ChatGoogleGenerativeAI(**kwargs)


def _retryable(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(k in text for k in ("429", "rate limit", "ratelimit", "resource_exhausted", "quota", "503", "overloaded", "timeout"))


class GeminiLlm:
    def __init__(self, settings: LlmSettings, chat_model=None, usage_sink: Callable[[LlmUsage], None] | None = None):
        self.model_name = settings.gemini_model
        self._chat = chat_model or build_chat_model(settings)
        self.usage_sink = usage_sink

    @retry(stop=stop_after_attempt(4), wait=wait_exponential_jitter(initial=3, max=60),
           retry=retry_if_exception(_retryable), reraise=True)
    def _invoke(self, runnable, messages, config):
        return runnable.invoke(messages, config=config)

    def structured(self, schema: type[T], system: str, user: str, purpose: str) -> tuple[T | None, str | None]:
        runnable = self._chat.with_structured_output(schema, include_raw=True)
        config = {"run_name": f"llm_{purpose}", "tags": ["gemini"], "metadata": {"purpose": purpose, "model": self.model_name}}
        t0 = time.perf_counter()
        out = self._invoke(runnable, [SystemMessage(system), HumanMessage(user)], config)
        meta = getattr(out.get("raw"), "usage_metadata", None) or {}
        usage = LlmUsage(purpose, self.model_name, int(meta.get("input_tokens", 0)), int(meta.get("output_tokens", 0)),
                         int((time.perf_counter() - t0) * 1000))
        if self.usage_sink:
            self.usage_sink(usage)
        parsed, error = out.get("parsed"), out.get("parsing_error")
        if parsed is not None and not isinstance(parsed, schema):
            parsed = schema.model_validate(parsed)
        return parsed, (str(error) if error else None)
