"""Runs one document end to end and reports the outcome as a plain dict."""
from __future__ import annotations

import logging
import shutil

from langchain_core.tracers.context import collect_runs

from src.core.config import AppSettings, get_settings
from src.core.errors import PermanentError, TransientError
from src.core.logging import appointment_id_var, log_event
from src.pipeline.doc_nodes import DocumentDeps, DocumentPipeline, build_default_doc_deps, build_document_graph
from src.summarization import DocumentSummary, render_document_markdown

logger = logging.getLogger(__name__)

EXIT_CODES = {"completed": 0, "failed": 1, "blocked": 2, "rejected": 3}


def _report_doc_failure(deps: DocumentDeps, document_id: str, error_message: str, error_obj: dict) -> None:
    try:
        deps.backend.save_document_summary(
            document_id,
            None,
            "",
            {"model": deps.llm.model_name, "guardrails_passed": False, "urgent_flags": [],
             "metrics": deps.metrics.to_dict()},
            status=2,
            error_message=error_message,
            error=error_obj,
        )
    except Exception as exc:
        logger.warning("could not report document failure to backend: %s", exc)


def run_document(
    document_id: str,
    *,
    source: str | list[str] | None = None,
    settings: AppSettings | None = None,
    deps: DocumentDeps | None = None,
    dry_run: bool = False,
    include_summary: bool = False,
) -> dict:
    settings = settings or get_settings()
    document_id = str(document_id)
    appointment_id_var.set(document_id)
    deps = deps or build_default_doc_deps(settings, document_id, dry_run)
    pipeline = DocumentPipeline(deps)
    graph = build_document_graph(pipeline)
    config = {
        "run_name": "document_summary",
        "tags": ["doctoray-ai", "document", "llm"],
        "metadata": {"document_id": document_id, "llm_model": deps.llm.model_name},
    }

    initial_state: dict = {"document_id": document_id}
    if source:
        initial_state["document_urls"] = [source] if isinstance(source, str) else list(source)

    final: dict = {}
    status, error, retryable, trace_id = "failed", None, False, None
    try:
        with collect_runs() as collector:
            final = graph.invoke(initial_state, config=config)
        trace_id = str(collector.traced_runs[0].id) if collector.traced_runs else None
        if final.get("blocked"):
            status = "blocked"
            block_reasons = final.get("block_reasons") or []
            error_message = "; ".join(block_reasons) if block_reasons else "blocked by input guardrails"
            _report_doc_failure(deps, document_id, error_message,
                                {"type": "blocked", "reasons": block_reasons, "retryable": False})
        elif final.get("summary_saved"):
            status = "completed"
        else:
            status = "rejected"
    except TransientError as exc:
        error, retryable = str(exc), True
        _report_doc_failure(deps, document_id, error, {"type": type(exc).__name__, "message": error, "retryable": True})
    except PermanentError as exc:
        error = str(exc)
        _report_doc_failure(deps, document_id, error, {"type": type(exc).__name__, "message": error, "retryable": False})
    except Exception as exc:
        logger.exception("document pipeline crashed")
        error = f"{type(exc).__name__}: {exc}"
        _report_doc_failure(deps, document_id, error,
                            {"type": type(exc).__name__, "message": str(exc), "retryable": False})
    finally:
        shutil.rmtree(deps.workdir, ignore_errors=True)

    report = final.get("guardrail_report") or {}
    summary_data = final.get("summary") or {}
    metrics = deps.metrics.to_dict()
    result = {
        "report_type": "document_summary",
        "document_id": document_id,
        "document_type": summary_data.get("document_type"),
        "status": status,
        "exit_code": EXIT_CODES[status],
        "retryable": retryable,
        "error": error,
        "dry_run": dry_run,
        "summary_saved": bool(final.get("summary_saved")),
        "block_reasons": final.get("block_reasons") if final.get("blocked") else None,
        "guardrails_passed": report.get("passed"),
        "guardrail_issues": report.get("issues", []),
        "urgent_flags": report.get("urgent_flags", []),
        "pii_counts": final.get("pii_counts"),
        "trace_id": trace_id,
        "metrics": metrics,
    }
    if include_summary and final.get("summary"):
        result["summary"] = final["summary"]
        result["summary_markdown"] = render_document_markdown(DocumentSummary.model_validate(final["summary"]))
    try:
        result["local_report"] = deps.local.write(document_id, "document_run_report.json", result)
    except OSError as exc:
        logger.warning("could not write local document run report: %s", exc)
    log_event(logger, "document run finished", status=status, total_ms=metrics["total_ms"],
              cost_usd=metrics["cost_usd"]["total"])
    return result
