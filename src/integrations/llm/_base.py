"""Shared LangChain structured-output helper for LLM adapters (retries, LangSmith metadata, usage accounting)."""
from __future__ import annotations

import time
from typing import Callable, TypeVar

import langsmith as ls
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from src.core.metrics import LlmUsage

T = TypeVar("T", bound=BaseModel)


def _retryable(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(k in text for k in ("429", "rate limit", "ratelimit", "resource_exhausted", "quota", "503", "overloaded", "timeout"))


class LangChainStructuredLlm:
    """Implements core.llm.StructuredLlm for any LangChain chat model supporting `.with_structured_output()`."""

    def __init__(self, model_name: str, chat_model, tag: str, usage_sink: Callable[[LlmUsage], float | None] | None = None):
        self.model_name = model_name
        self._chat = chat_model
        self._tag = tag
        self.usage_sink = usage_sink

    @retry(stop=stop_after_attempt(4), wait=wait_exponential_jitter(initial=3, max=60),
           retry=retry_if_exception(_retryable), reraise=True)
    def _invoke(self, runnable, messages, config):
        return runnable.invoke(messages, config=config)

    def structured(self, schema: type[T], system: str, user: str, purpose: str) -> tuple[T | None, str | None]:
        runnable = self._chat.with_structured_output(schema, include_raw=True)
        config = {"run_name": f"llm_{purpose}", "tags": [self._tag],
                  "metadata": {"purpose": purpose, "model": self.model_name}}
        t0 = time.perf_counter()
        with ls.trace(name=f"llm_{purpose}", run_type="chain",
                      inputs={"purpose": purpose, "model": self.model_name}) as rt:
            out = self._invoke(runnable, [SystemMessage(system), HumanMessage(user)], config)
            meta = getattr(out.get("raw"), "usage_metadata", None) or {}
            input_tokens = int(meta.get("input_tokens", 0))
            output_tokens = int(meta.get("output_tokens", 0))
            latency_ms = int((time.perf_counter() - t0) * 1000)
            usage = LlmUsage(purpose, self.model_name, input_tokens, output_tokens, latency_ms)
            cost_usd = self.usage_sink(usage) if self.usage_sink else None
            rt.end(outputs={"input_tokens": input_tokens, "output_tokens": output_tokens,
                            "latency_ms": latency_ms, "cost_usd": cost_usd})
        parsed, error = out.get("parsed"), out.get("parsing_error")
        if parsed is not None and not isinstance(parsed, schema):
            parsed = schema.model_validate(parsed)
        return parsed, (str(error) if error else None)
