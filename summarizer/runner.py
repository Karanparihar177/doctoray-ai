"""Runs one appointment end to end and reports the outcome as a plain dict (also printed as JSON by the CLI)."""
from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path

from langchain_core.tracers.context import collect_runs

from summarizer.backend import BackendClient
from summarizer.config import Settings, get_settings
from summarizer.errors import PermanentError, TransientError
from summarizer.graph import Deps, Pipeline
from summarizer.guardrails.input import InputGuardrails
from summarizer.guardrails.output import OutputGuardrails
from summarizer.llm import LLMService
from summarizer.logging_setup import appointment_id_var, log_event
from summarizer.media import FfmpegMedia
from summarizer.metrics import RunMetrics
from summarizer.pii import PiiRedactor
from summarizer.storage import LocalCopy
from summarizer.stt import DeepgramStt

logger = logging.getLogger(__name__)

EXIT_CODES = {"completed": 0, "failed": 1, "blocked": 2, "rejected": 3}


def build_default_deps(settings: Settings, appointment_id: str, dry_run: bool = False) -> Deps:
    metrics = RunMetrics(settings.gemini_price_input_per_m, settings.gemini_price_output_per_m, settings.deepgram_price_per_hour)
    llm = LLMService(settings, usage_sink=metrics.record_llm)
    return Deps(
        settings=settings, backend=BackendClient(settings, dry_run=dry_run), media=FfmpegMedia(settings),
        stt=DeepgramStt(settings), llm=llm, pii=PiiRedactor(settings.pii_engine, "en", settings.pii_score_threshold),
        input_guard=InputGuardrails(settings, llm), output_guard=OutputGuardrails(settings, llm), metrics=metrics,
        local=LocalCopy(settings.output_dir, settings.save_local_copy),
        workdir=Path(settings.work_dir) / f"{appointment_id}-{uuid.uuid4().hex[:8]}")


def run(appointment_id: str, *, settings: Settings | None = None, deps: Deps | None = None, dry_run: bool = False) -> dict:
    settings = settings or get_settings()
    appointment_id = str(appointment_id)
    appointment_id_var.set(appointment_id)
    deps = deps or build_default_deps(settings, appointment_id, dry_run)
    pipeline = Pipeline(deps)
    graph = pipeline.build()
    config = {"run_name": "appointment_summary", "tags": ["doctoray-ai", "deepgram", "gemini"],
              "metadata": {"appointment_id": appointment_id, "llm_model": deps.llm.model_name}}

    final: dict = {}
    status, error, retryable, trace_id = "failed", None, False, None
    try:
        with collect_runs() as collector:
            final = graph.invoke({"appointment_id": appointment_id}, config=config)
        trace_id = str(collector.traced_runs[0].id) if collector.traced_runs else None
        if final.get("blocked"):
            status = "blocked"
        elif final.get("summary_saved"):
            status = "completed"
        else:
            status = "rejected"
    except TransientError as exc:
        error, retryable = str(exc), True
    except PermanentError as exc:
        error = str(exc)
    except Exception as exc:  # unexpected bug: report it instead of crashing without a result
        logger.exception("pipeline crashed")
        error = f"{type(exc).__name__}: {exc}"
    finally:
        shutil.rmtree(deps.workdir, ignore_errors=True)  # videos / audio / raw temp file never outlive the run

    report = final.get("guardrail_report") or {}
    metrics = deps.metrics.to_dict()
    result = {
        "appointment_id": appointment_id, "status": status, "exit_code": EXIT_CODES[status], "retryable": retryable,
        "error": error, "dry_run": dry_run,
        "transcript_saved": pipeline.transcript_saved, "summary_saved": bool(final.get("summary_saved")),
        "block_reasons": final.get("block_reasons") if final.get("blocked") else None,
        "guardrails_passed": report.get("passed"), "guardrail_issues": report.get("issues", []),
        "urgent_flags": report.get("urgent_flags", []), "pii_counts": final.get("pii_counts"),
        "trace_id": trace_id, "metrics": metrics,
    }
    try:
        result["local_report"] = deps.local.write(appointment_id, "run_report.json", result)
    except OSError as exc:  # never let a local-disk problem hide the real outcome
        logger.warning("could not write local run report: %s", exc)
    log_event(logger, "run finished", status=status, total_ms=metrics["total_ms"], cost_usd=metrics["cost_usd"]["total"])
    return result
