"""Runs one appointment end to end and reports the outcome as a plain dict (also printed as JSON by the CLI)."""
from __future__ import annotations

import logging
import shutil

from langchain_core.tracers.context import collect_runs

from src.core.config import AppSettings, get_settings
from src.core.errors import PermanentError, TransientError
from src.core.logging import appointment_id_var, log_event
from src.pipeline.container import build_default_deps
from src.pipeline.graph import build_graph
from src.pipeline.nodes import Pipeline
from src.pipeline.ports import Deps
from src.summarization import ClinicalSummary, render_markdown

logger = logging.getLogger(__name__)

EXIT_CODES = {"completed": 0, "failed": 1, "blocked": 2, "rejected": 3}


def _report_failure(deps: Deps, appointment_id: str, transcript_saved: bool, error_message: str, error_obj: dict) -> None:
    """Notify the backend of a failure before transcript (save_transcript) or before summary (save_summary)."""
    try:
        if not transcript_saved:
            deps.backend.save_transcript(
                appointment_id,
                {"segments": []},
                "",
                status=2,
                error_message=error_message,
                error=error_obj,
            )
        else:
            deps.backend.save_summary(
                appointment_id,
                None,
                "",
                {"model": deps.llm.model_name, "guardrails_passed": False, "urgent_flags": []},
                status=2,
                error_message=error_message,
                error=error_obj,
            )
    except Exception as report_exc:
        logger.warning("could not report failure to backend: %s", report_exc)


def run(
    appointment_id: str,
    *,
    settings: AppSettings | None = None,
    deps: Deps | None = None,
    dry_run: bool = False,
    video_urls: list[str] | None = None,
    include_summary: bool = False,
) -> dict:
    settings = settings or get_settings()
    appointment_id = str(appointment_id)
    appointment_id_var.set(appointment_id)
    deps = deps or build_default_deps(settings, appointment_id, dry_run)
    pipeline = Pipeline(deps)
    graph = build_graph(pipeline)
    config = {"run_name": "appointment_summary",
              "tags": ["doctoray-ai", deps.stt.name, deps.llm.model_name],
              "metadata": {"appointment_id": appointment_id, "llm_model": deps.llm.model_name,
                           "stt_provider": deps.stt.name, "stt_model": deps.stt.model}}

    final: dict = {}
    status, error, retryable, trace_id = "failed", None, False, None
    try:
        initial_state: dict = {"appointment_id": appointment_id}
        if video_urls:
            initial_state["video_urls"] = list(video_urls)
        with collect_runs() as collector:
            final = graph.invoke(initial_state, config=config)
        trace_id = str(collector.traced_runs[0].id) if collector.traced_runs else None
        if final.get("blocked"):
            status = "blocked"
            block_reasons = final.get("block_reasons") or []
            error_message = "; ".join(block_reasons) if block_reasons else "blocked by input guardrails"
            _report_failure(deps, appointment_id, pipeline.transcript_saved, error_message,
                            {"type": "blocked", "reasons": block_reasons, "retryable": False})
        elif final.get("summary_saved"):
            status = "completed"
        else:
            status = "rejected"
    except TransientError as exc:
        error, retryable = str(exc), True
        _report_failure(deps, appointment_id, pipeline.transcript_saved, error,
                        {"type": type(exc).__name__, "message": error, "retryable": True})
    except PermanentError as exc:
        error = str(exc)
        _report_failure(deps, appointment_id, pipeline.transcript_saved, error,
                        {"type": type(exc).__name__, "message": error, "retryable": False})
    except Exception as exc:  # unexpected bug: report it instead of crashing without a result
        logger.exception("pipeline crashed")
        error = f"{type(exc).__name__}: {exc}"
        _report_failure(deps, appointment_id, pipeline.transcript_saved, error,
                        {"type": type(exc).__name__, "message": str(exc), "retryable": False})
    finally:
        logger.info("completed run for appointment %s with status=%s, error=%s, retryable=%s", appointment_id, status, error, retryable)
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
    if include_summary and final.get("summary"):
        result["summary"] = final["summary"]
        result["summary_markdown"] = render_markdown(ClinicalSummary.model_validate(final["summary"]))
    try:
        result["local_report"] = deps.local.write(appointment_id, "run_report.json", result)
    except OSError as exc:  # never let a local-disk problem hide the real outcome
        logger.warning("could not write local run report: %s", exc)
    log_event(logger, "run finished", status=status, total_ms=metrics["total_ms"], cost_usd=metrics["cost_usd"]["total"])
    return result
