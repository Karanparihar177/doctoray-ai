"""LangChain-based STT fallback composition (primary -> fallbacks via RunnableWithFallbacks)."""
from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

from langchain_core.runnables import Runnable, RunnableLambda

from src.core.config import SttSettings
from src.integrations.stt.deepgram import DeepgramStt
from src.integrations.stt.groq import GroqStt
from src.integrations.stt.sarvam import SarvamStt
from src.transcription.models import SttResult
from src.transcription.ports import SttProvider

logger = logging.getLogger(__name__)


def _to_runnable(provider: SttProvider) -> Runnable[tuple[Path, str | None], SttResult]:
    as_runnable = getattr(provider, "as_runnable", None)
    if callable(as_runnable):
        return as_runnable()
    return RunnableLambda(lambda req: provider.transcribe(req[0], req[1])).with_config({
        "run_name": f"stt_{provider.name}",
        "tags": ["stt", provider.name],
        "metadata": {"provider": provider.name, "model": provider.model},
    })


def _with_failure_log(
    provider: SttProvider, next_provider: SttProvider | None, role: str
) -> Runnable[tuple[Path, str | None], SttResult]:
    inner = _to_runnable(provider)
    if next_provider is None:
        return inner

    def _run(req: tuple[Path, str | None]) -> SttResult:
        try:
            return inner.invoke(req)
        except Exception as exc:
            logger.warning(
                "STT %s %s (%s) failed: %s; falling back to %s (%s)",
                role,
                provider.name,
                provider.model,
                exc,
                next_provider.name,
                next_provider.model,
            )
            raise

    return RunnableLambda(_run).with_config({
        "run_name": f"stt_{role}_{provider.name}",
        "tags": ["stt", provider.name],
    })


class FallbackStt:
    """Runs primary STT first, then each fallback in order via LangChain `with_fallbacks`."""

    def __init__(self, primary: SttProvider, fallbacks: SttProvider | Sequence[SttProvider]):
        fb_list: list[SttProvider] = (
            list(fallbacks) if isinstance(fallbacks, Sequence) else [fallbacks]
        )
        if not fb_list:
            raise ValueError("FallbackStt requires at least one fallback provider")
        self.primary = primary
        self.fallbacks = fb_list
        self.fallback = fb_list[0]
        self.name = primary.name
        self.model = primary.model

        ordered = [primary, *fb_list]
        primary_r = _with_failure_log(ordered[0], ordered[1], "primary")
        fallback_rs = [
            _with_failure_log(p, ordered[i + 1] if i + 1 < len(ordered) else None, "fallback")
            for i, p in enumerate(ordered[1:], start=1)
        ]
        self._chain: Runnable[tuple[Path, str | None], SttResult] = primary_r.with_fallbacks(
            fallback_rs, exceptions_to_handle=(Exception,)
        ).with_config({
            "run_name": "stt_with_fallback",
            "tags": ["stt", *(p.name for p in ordered)],
        })

    def as_runnable(self) -> Runnable[tuple[Path, str | None], SttResult]:
        return self._chain

    def transcribe(self, audio: Path, language: str | None) -> SttResult:
        return self._chain.invoke((audio, language))


def build_stt_provider(settings: SttSettings) -> SttProvider:
    """Select configured STT provider(s) in priority order: Deepgram -> Groq -> Sarvam."""
    providers: list[SttProvider] = []
    if settings.deepgram_api_key:
        providers.append(DeepgramStt(settings))
    if settings.groq_api_key:
        providers.append(GroqStt(settings))
    if settings.sarvam_api_key:
        providers.append(SarvamStt(settings))

    if len(providers) >= 2:
        return FallbackStt(providers[0], providers[1:])
    if len(providers) == 1:
        return providers[0]
    return DeepgramStt(settings)
