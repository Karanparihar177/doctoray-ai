"""LangChain-based LLM fallback composition (primary -> fallbacks via RunnableWithFallbacks)."""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import TypeVar

from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from src.core.config import LlmSettings
from src.core.llm import StructuredLlm
from src.core.metrics import LlmUsage
from src.integrations.llm.gemini import GeminiLlm
from src.integrations.llm.groq import GroqLlm

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class FallbackLlm:
    """Runs primary StructuredLlm first; falls back to secondary StructuredLlm via LangChain `with_fallbacks`."""

    def __init__(self, primary: StructuredLlm, fallbacks: StructuredLlm | Sequence[StructuredLlm]):
        fb_list = list(fallbacks) if isinstance(fallbacks, Sequence) else [fallbacks]
        if not fb_list:
            raise ValueError("FallbackLlm requires at least one fallback provider")
        self.primary = primary
        self.fallbacks = fb_list
        self.model_name = primary.model_name

    def structured(self, schema: type[T], system: str, user: str, purpose: str) -> tuple[T | None, str | None]:
        ordered = [self.primary, *self.fallbacks]

        def _make_step(idx: int, llm: StructuredLlm):
            next_llm = ordered[idx + 1] if idx + 1 < len(ordered) else None

            def _call(_: dict) -> tuple[T | None, str | None]:
                try:
                    return llm.structured(schema, system, user, purpose)
                except Exception as exc:
                    if next_llm is not None:
                        logger.warning(
                            "LLM %s (%s) failed for %s: %s; falling back to %s",
                            llm.model_name,
                            type(llm).__name__,
                            purpose,
                            exc,
                            next_llm.model_name,
                        )
                    raise

            return RunnableLambda(_call).with_config({
                "run_name": f"llm_{purpose}_{llm.model_name}",
                "metadata": {"purpose": purpose, "model": llm.model_name},
            })

        chain = _make_step(0, ordered[0]).with_fallbacks(
            [_make_step(i, llm) for i, llm in enumerate(ordered[1:], start=1)],
            exceptions_to_handle=(Exception,),
        ).with_config({
            "run_name": f"llm_with_fallback_{purpose}",
            "tags": ["llm", "fallback"],
        })
        return chain.invoke({})


def build_llm_provider(
    settings: LlmSettings,
    usage_sink: Callable[[LlmUsage], None] | None = None,
) -> StructuredLlm:
    """Select configured LLM provider(s): Gemini primary with Groq fallback when both keys exist."""
    if settings.gemini_api_key and settings.groq_llm_api_key:
        return FallbackLlm(
            GeminiLlm(settings, usage_sink=usage_sink),
            GroqLlm(settings, usage_sink=usage_sink),
        )
    if settings.groq_llm_api_key:
        return GroqLlm(settings, usage_sink=usage_sink)
    return GeminiLlm(settings, usage_sink=usage_sink)
