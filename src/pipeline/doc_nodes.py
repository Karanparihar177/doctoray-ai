"""Document summarization pipeline stages, LangGraph wiring, and dependency container."""
from __future__ import annotations

import functools
import json
import logging
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import langsmith as ls
from langgraph.graph import END, START, StateGraph

from src.core.config import AppSettings
from src.core.errors import PermanentError
from src.core.logging import log_event
from src.core.metrics import RunMetrics
from src.guardrails import (
    DocumentInputGuardrails,
    DocumentOutputGuardrails,
    LlmDocumentInputScreen,
    LlmGroundednessJudge,
)
from src.integrations.backend_api import BackendClient
from src.integrations.document import DocumentExtractor
from src.integrations.llm import build_llm_provider
from src.integrations.storage import LocalCopy, VideoDownloader
from src.pipeline.doc_state import DocumentPipelineState
from src.pipeline.ports import ArtifactStore, DocumentApi, VideoFetcher
from src.privacy import PiiRedactor
from src.summarization import (
    DocumentSummarizationService,
    DocumentSummarizer,
    DocumentSummary,
    render_document_markdown,
)

logger = logging.getLogger(__name__)


@dataclass
class DocumentDeps:
    settings: AppSettings
    backend: DocumentApi
    downloader: VideoFetcher
    doc_extractor: DocumentExtractor
    llm: DocumentSummarizer
    pii: PiiRedactor
    input_guard: DocumentInputGuardrails
    output_guard: DocumentOutputGuardrails
    metrics: RunMetrics
    local: ArtifactStore
    workdir: Path


def build_default_doc_deps(settings: AppSettings, document_id: str, dry_run: bool = False) -> DocumentDeps:
    if settings.llm.gemini_api_key:
        llm_price_in, llm_price_out = settings.llm.gemini_price_input_per_m, settings.llm.gemini_price_output_per_m
    else:
        llm_price_in, llm_price_out = settings.llm.groq_llm_price_input_per_m, settings.llm.groq_llm_price_output_per_m
    metrics = RunMetrics(llm_price_in, llm_price_out)
    llm = build_llm_provider(settings.llm, usage_sink=metrics.record_llm)
    return DocumentDeps(
        settings=settings,
        backend=BackendClient(settings.backend, dry_run=dry_run or not settings.backend.base_url),
        downloader=VideoDownloader(settings.storage),
        doc_extractor=DocumentExtractor(settings.llm),
        llm=DocumentSummarizationService(llm, settings.llm.summary_language),
        pii=PiiRedactor(settings.privacy.pii_engine, settings.privacy.pii_languages, settings.privacy.pii_score_threshold),
        input_guard=DocumentInputGuardrails(settings.guardrails, LlmDocumentInputScreen(llm)),
        output_guard=DocumentOutputGuardrails(settings.guardrails, LlmGroundednessJudge(llm)),
        metrics=metrics,
        local=LocalCopy(settings.storage.output_dir, settings.storage.save_local_copy, prefix="doc-"),
        workdir=Path(settings.storage.work_dir) / f"doc-{document_id}-{uuid.uuid4().hex[:8]}",
    )


def _stage(name: str):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(self: "DocumentPipeline", state: DocumentPipelineState):
            t0 = time.perf_counter()
            with ls.trace(name=name, run_type="chain", inputs=dict(state)) as rt:
                try:
                    result = fn(self, state)
                    rt.end(outputs=result or {})
                    return result
                except Exception as exc:
                    rt.end(error=str(exc))
                    raise
                finally:
                    ms = int((time.perf_counter() - t0) * 1000)
                    self.d.metrics.add_stage_time(name, ms)
                    log_event(logger, f"stage {name} finished", stage=name, duration_ms=ms)
        return wrapper
    return decorator


class DocumentPipeline:
    def __init__(self, deps: DocumentDeps):
        self.d = deps
        self.s = deps.settings

    @_stage("fetch_document")
    def fetch_document(self, state: DocumentPipelineState):
        refs = state.get("document_urls") or self.d.backend.get_document_refs(state["document_id"])
        if isinstance(refs, str):
            refs = [refs]
        refs = [str(r).strip() for r in refs if str(r).strip()]
        if not refs:
            raise PermanentError(f"document {state['document_id']} has no source file or URL")
        log_event(logger, "documents found", count=len(refs))

        paths: list[str] = []
        for i, ref in enumerate(refs):
            local_candidate = Path(ref)
            if not ref.startswith(("http://", "https://", "s3://")) and local_candidate.is_file():
                paths.append(str(local_candidate))
            else:
                paths.append(str(self.d.downloader.download(ref, self.d.workdir, f"doc_{i:02d}")))
        return {"document_paths": paths}

    @_stage("extract_text")
    def extract_text(self, state: DocumentPipelineState):
        self.d.workdir.mkdir(parents=True, exist_ok=True)
        chunks: list[str] = []
        for path in state["document_paths"]:
            chunks.append(self.d.doc_extractor.extract(Path(path)))
        full_text = "\n\n".join(c for c in chunks if c.strip()).strip()
        if not full_text:
            raise PermanentError("no readable text found in the document")

        lines = [ln.strip() for ln in full_text.splitlines() if ln.strip()]
        segments = [{"start": 0.0, "end": 0.0, "speaker": None, "text": ln} for ln in lines]
        raw = {"document_id": state["document_id"], "segments": segments, "text": full_text}
        raw_path = self.d.workdir / "document.raw.json"
        raw_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        self.d.local.write(state["document_id"], "document_text.json", raw)
        return {"raw_document_path": str(raw_path)}

    @_stage("input_guardrails")
    def input_guardrails(self, state: DocumentPipelineState):
        raw = json.loads(Path(state["raw_document_path"]).read_text(encoding="utf-8"))
        redacted, totals = [], {}
        for seg in raw["segments"]:
            text, counts = self.d.pii.redact(seg["text"])
            for k, v in counts.items():
                totals[k] = totals.get(k, 0) + v
            redacted.append({**seg, "text": text})
        text_redacted = "\n".join(s["text"] for s in redacted)
        words = sum(len(s["text"].split()) for s in redacted)
        result = self.d.input_guard.run(text_redacted, words)
        log_event(logger, "document input guardrails", blocked=result.blocked, reasons=result.reasons, pii=totals)
        return {"segments_redacted": redacted, "text_redacted": text_redacted, "pii_counts": totals,
                "blocked": result.blocked, "block_reasons": result.reasons}

    def route_after_input(self, state: DocumentPipelineState) -> str:
        return "blocked" if state.get("blocked") else "summarise"

    @_stage("summarise")
    def summarise(self, state: DocumentPipelineState):
        result = self.d.llm.summarise(state["text_redacted"], feedback=state.get("feedback"))
        return {"summary": result.summary.model_dump() if result.summary else None, "parse_error": result.parse_error,
                "attempt": state.get("attempt", 0) + 1}

    @_stage("output_guardrails")
    def output_guardrails(self, state: DocumentPipelineState):
        summary = DocumentSummary.model_validate(state["summary"]) if state.get("summary") else None
        checked, report = self.d.output_guard.evaluate(summary, state.get("parse_error"),
                                                       state["segments_redacted"], state["text_redacted"])
        feedback = None if report.passed else self.d.output_guard.retry_feedback(report, state.get("parse_error"))
        log_event(logger, "document output guardrails", passed=report.passed, ungrounded_ratio=report.ungrounded_ratio,
                  issues=len(report.issues), attempt=state.get("attempt"))
        return {"summary": checked.model_dump() if checked else None, "guardrail_report": report.model_dump(),
                "output_passed": report.passed, "feedback": feedback}

    def route_after_output(self, state: DocumentPipelineState) -> str:
        if state.get("output_passed") or state.get("attempt", 1) >= self.s.guardrails.max_summary_attempts:
            return "save"
        return "retry"

    @_stage("save_summary")
    def save_summary(self, state: DocumentPipelineState):
        document_id, report, passed = state["document_id"], state["guardrail_report"], state.get("output_passed", False)
        summary = DocumentSummary.model_validate(state["summary"]) if state.get("summary") else None
        if summary is None or (not passed and self.s.guardrails.on_output_guardrail_failure == "skip"):
            self.d.local.write(document_id, "document_summary_rejected.json",
                               {"summary": state.get("summary"), "guardrail_report": report})
            issues = report.get("issues", [])
            issue_messages = [issue.get("message", "") for issue in issues if isinstance(issue, dict)]
            reason = "; ".join(message for message in issue_messages if message)
            if not reason:
                reason = "The document summary did not pass the medical content checks."
            self.d.backend.save_document_summary(
                document_id,
                None,
                "",
                {"model": self.d.llm.model_name, "document_type": None, "guardrails_passed": False,
                 "urgent_flags": report.get("urgent_flags", []), "metrics": self.d.metrics.to_dict()},
                status=2,
                error_message=reason,
                error={"type": "guardrail_rejection", "issues": issues, "retryable": False},
            )
            return {"summary_saved": False}
        markdown = render_document_markdown(summary)
        m = self.d.metrics.to_dict()
        self.d.backend.save_document_summary(document_id, summary, markdown, {
            "model": self.d.llm.model_name,
            "document_type": summary.document_type,
            "guardrails_passed": passed,
            "urgent_flags": report.get("urgent_flags", []),
            "metrics": m,
        })
        self.d.local.write(document_id, "document_summary.json",
                           {"markdown": markdown, "summary": summary.model_dump(), "guardrail_report": report})
        # Emit aggregated cost spans so they appear as named children in LangSmith.
        with ls.trace(name="cost_summary", run_type="chain", inputs={"document_id": document_id}) as rt:
            rt.end(outputs={
                "llm_summary": {
                    "total_input_tokens": m["llm_tokens"]["input"],
                    "total_output_tokens": m["llm_tokens"]["output"],
                    "cost_usd": m["cost_usd"]["llm"],
                    "calls": m["llm_calls"],
                },
                "cost_metric": {
                    "llm_usd": m["cost_usd"]["llm"],
                    "total_usd": m["cost_usd"]["total"],
                },
            })
        return {"summary_saved": True}


def build_document_graph(pipeline: DocumentPipeline):
    g = StateGraph(DocumentPipelineState)
    for name in ("fetch_document", "extract_text", "input_guardrails", "summarise", "output_guardrails", "save_summary"):
        g.add_node(name, getattr(pipeline, name))
    g.add_edge(START, "fetch_document")
    g.add_edge("fetch_document", "extract_text")
    g.add_edge("extract_text", "input_guardrails")
    g.add_conditional_edges("input_guardrails", pipeline.route_after_input, {"blocked": END, "summarise": "summarise"})
    g.add_edge("summarise", "output_guardrails")
    g.add_conditional_edges("output_guardrails", pipeline.route_after_output, {"retry": "summarise", "save": "save_summary"})
    g.add_edge("save_summary", END)
    return g.compile()
