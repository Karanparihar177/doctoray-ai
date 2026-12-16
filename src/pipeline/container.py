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
    metrics = RunMetrics(settings.llm.gemini_price_input_per_m, settings.llm.gemini_price_output_per_m,
                         settings.stt.deepgram_price_per_hour)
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
