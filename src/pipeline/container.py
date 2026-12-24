"""Composition root: the ONLY place that picks concrete implementations (Deepgram, Gemini, ffmpeg, ...).
Swapping a provider means changing a line here, not the pipeline or the domain modules."""
from __future__ import annotations

import uuid
from pathlib import Path

from src.core.config import AppSettings
from src.core.metrics import RunMetrics
from src.guardrails import InputGuardrails, LlmGroundednessJudge, LlmInputScreen, OutputGuardrails
from src.integrations.backend_api import BackendClient
from src.integrations.llm import build_llm_provider
from src.integrations.media import FfmpegMedia
from src.integrations.storage import LocalCopy, VideoDownloader
from src.integrations.stt import build_stt_provider
from src.pipeline.ports import Deps
from src.privacy import PiiRedactor
from src.summarization import SummarizationService


def build_default_deps(settings: AppSettings, appointment_id: str, dry_run: bool = False) -> Deps:
    # Pick LLM prices for whichever provider will actually run (Gemini primary, Groq fallback).
    if settings.llm.gemini_api_key:
        llm_price_in = settings.llm.gemini_price_input_per_m
        llm_price_out = settings.llm.gemini_price_output_per_m
    else:
        llm_price_in = settings.llm.groq_llm_price_input_per_m
        llm_price_out = settings.llm.groq_llm_price_output_per_m
    # Pick STT price for whichever provider will actually run (Deepgram > Groq > Sarvam).
    if settings.stt.deepgram_api_key:
        stt_price = settings.stt.deepgram_price_per_hour
    elif settings.stt.groq_api_key:
        stt_price = settings.stt.groq_price_per_hour
    else:
        stt_price = settings.stt.sarvam_price_per_hour
    metrics = RunMetrics(llm_price_in, llm_price_out, stt_price)
    llm = build_llm_provider(settings.llm, usage_sink=metrics.record_llm)
    return Deps(
        settings=settings,
        backend=BackendClient(settings.backend, dry_run=dry_run),
        downloader=VideoDownloader(settings.storage),
        media=FfmpegMedia(settings.media),
        stt=build_stt_provider(settings.stt),
        llm=SummarizationService(llm, settings.llm.summary_language),
        pii=PiiRedactor(settings.privacy.pii_engine, settings.privacy.pii_languages, settings.privacy.pii_score_threshold),
        input_guard=InputGuardrails(settings.guardrails, LlmInputScreen(llm)),
        output_guard=OutputGuardrails(settings.guardrails, LlmGroundednessJudge(llm)),
        metrics=metrics,
        local=LocalCopy(settings.storage.output_dir, settings.storage.save_local_copy, prefix="apt-"),
        workdir=Path(settings.storage.work_dir) / f"{appointment_id}-{uuid.uuid4().hex[:8]}",
    )
