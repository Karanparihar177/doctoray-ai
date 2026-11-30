"""LangGraph pipeline.

START -> fetch_videos -> extract_audio -> transcribe -> save_transcript -> input_guardrails
      -> blocked?  -> END
      -> summarise -> output_guardrails -> retry once (back to summarise) | save_summary -> END
"""
from __future__ import annotations

import functools
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import langsmith as ls
from langgraph.graph import END, START, StateGraph

from summarizer.config import Settings
from summarizer.errors import PermanentError
from summarizer.guardrails.input import InputGuardrails
from summarizer.guardrails.output import OutputGuardrails
from summarizer.logging_setup import log_event
from summarizer.metrics import RunMetrics
from summarizer.payloads import build_summary_payload, build_transcript_payload
from summarizer.pipeline_state import PipelineState
from summarizer.pii import PiiRedactor
from summarizer.render import render_markdown
from summarizer.schemas import ClinicalSummary
from summarizer.storage import LocalCopy
from summarizer.stt import Segment

logger = logging.getLogger(__name__)


@dataclass
class Deps:
    settings: Settings
    backend: Any
    media: Any
    stt: Any
    llm: Any
    pii: PiiRedactor
    input_guard: InputGuardrails
    output_guard: OutputGuardrails
    metrics: RunMetrics
    local: LocalCopy
    workdir: Path


def format_transcript(segments: list[dict]) -> str:
    lines = []
    for s in segments:
        mm, ss = divmod(int(s["start"]), 60)
        who = f"{s['speaker']}: " if s.get("speaker") else ""
        lines.append(f"[{mm:02d}:{ss:02d}] {who}{s['text']}")
    return "\n".join(lines)


def _stage(name: str):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(self: "Pipeline", state: PipelineState):
            t0 = time.perf_counter()
            try:
                return fn(self, state)
            finally:
                ms = int((time.perf_counter() - t0) * 1000)
                self.d.metrics.add_stage_time(name, ms)
                log_event(logger, f"stage {name} finished", stage=name, duration_ms=ms)
        return wrapper
    return decorator


class Pipeline:
    def __init__(self, deps: Deps):
        self.d = deps
        self.s = deps.settings
        self.transcript_saved = False  # read by the runner, so a failure after this point is reported accurately

    def build(self):
        g = StateGraph(PipelineState)
        for name in ("fetch_videos", "extract_audio", "transcribe", "save_transcript", "input_guardrails",
                     "summarise", "output_guardrails", "save_summary"):
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "fetch_videos")
        g.add_edge("fetch_videos", "extract_audio")
        g.add_edge("extract_audio", "transcribe")
        g.add_edge("transcribe", "save_transcript")
        g.add_edge("save_transcript", "input_guardrails")
        g.add_conditional_edges("input_guardrails", self.route_after_input, {"summarise": "summarise", "blocked": END})
        g.add_edge("summarise", "output_guardrails")
        g.add_conditional_edges("output_guardrails", self.route_after_output, {"retry": "summarise", "save": "save_summary"})
        g.add_edge("save_summary", END)
        return g.compile()

    # ---------------------------------------------------------------- video -> audio -> transcript
    @_stage("fetch_videos")
    def fetch_videos(self, state: PipelineState):
        refs = self.d.backend.get_video_refs(state["appointment_id"])
        log_event(logger, "videos found", count=len(refs))
        paths = [str(self.d.backend.download_video(ref, self.d.workdir, f"video_{i:02d}")) for i, ref in enumerate(refs)]
        return {"video_paths": paths}

    @_stage("extract_audio")
    def extract_audio(self, state: PipelineState):
        audio_paths, durations = [], []
        for i, video in enumerate(state["video_paths"]):
            out = self.d.media.extract_audio(Path(video), self.d.workdir / f"audio_{i:02d}.{self.s.audio_format}")
            durations.append(self.d.media.duration(out))
            audio_paths.append(str(out))
            # Path(video).unlink(missing_ok=True)  # the video is no longer needed once the audio exists
        total = sum(durations)
        if total < 1:
            raise PermanentError("the video contains no usable audio")
        return {"audio_paths": audio_paths, "audio_durations": durations, "audio_seconds": total}

    @_stage("transcribe")
    def transcribe(self, state: PipelineState):
        language = None if self.s.stt_language.lower() in ("", "auto") else self.s.stt_language
        segments: list[Segment] = []
        detected, offset = None, 0.0
        for path, duration in zip(state["audio_paths"], state["audio_durations"]):
            with ls.trace(name="stt_transcribe", run_type="tool",
                          inputs={"provider": self.d.stt.name, "model": self.d.stt.model, "audio_seconds": round(duration, 1)}) as rt:
                result = self.d.stt.transcribe(Path(path), language)
                rt.end(outputs={"segments": len(result.segments), "language": result.language})
            segments += [Segment(x.start + offset, x.end + offset, x.speaker, x.text) for x in result.segments]
            detected = detected or result.language
            offset += duration  # multiple recordings of one appointment are joined in order
        if not segments:
            raise PermanentError("no speech detected in the recording")

        raw = {"provider": self.d.stt.name, "model": self.d.stt.model, "language": detected,
               "duration_seconds": round(state["audio_seconds"], 1), "segments": [asdict(x) for x in segments]}
        raw_path = self.d.workdir / "transcript.raw.json"
        raw_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        self.d.metrics.stt = {
            "provider": self.d.stt.name, "model": self.d.stt.model, "audio_seconds": raw["duration_seconds"],
            "cost_usd": round(state["audio_seconds"] / 3600 * self.s.deepgram_price_per_hour, 6)}
        return {"raw_transcript_path": str(raw_path), "stt_language": detected}

    @_stage("save_transcript")
    def save_transcript(self, state: PipelineState):
        """Persist the RAW transcript right away (backend API + local copy), before any guardrail or LLM step."""
        raw = json.loads(Path(state["raw_transcript_path"]).read_text(encoding="utf-8"))
        text = format_transcript(raw["segments"])
        self.d.backend.save_transcript(state["appointment_id"], build_transcript_payload(raw, text))
        self.d.local.write(state["appointment_id"], "transcript.json", {**raw, "text": text})
        self.transcript_saved = True
        return {"transcript_saved": True}

    # ------------------------------------------------------------------------------- summary
    @_stage("input_guardrails")
    def input_guardrails(self, state: PipelineState):
        raw = json.loads(Path(state["raw_transcript_path"]).read_text(encoding="utf-8"))
        redacted, totals = [], {}
        for seg in raw["segments"]:
            text, counts = self.d.pii.redact(seg["text"])  # 1. mask PII first
            for k, v in counts.items():
                totals[k] = totals.get(k, 0) + v
            redacted.append({**seg, "text": text})
        text = format_transcript(redacted)
        words = sum(len(s["text"].split()) for s in redacted)
        result = self.d.input_guard.run(text, words)  # 2. injection / off-topic / unsafe, on the masked text only
        log_event(logger, "input guardrails", blocked=result.blocked, reasons=result.reasons, pii=totals)
        return {"segments_redacted": redacted, "transcript_redacted": text, "pii_counts": totals,
                "blocked": result.blocked, "block_reasons": result.reasons}

    def route_after_input(self, state: PipelineState) -> str:
        return "blocked" if state.get("blocked") else "summarise"

    @_stage("summarise")
    def summarise(self, state: PipelineState):
        result = self.d.llm.summarise(state["transcript_redacted"], feedback=state.get("feedback"))
        return {"summary": result.summary.model_dump() if result.summary else None, "parse_error": result.parse_error,
                "attempt": state.get("attempt", 0) + 1}

    @_stage("output_guardrails")
    def output_guardrails(self, state: PipelineState):
        summary = ClinicalSummary.model_validate(state["summary"]) if state.get("summary") else None
        checked, report = self.d.output_guard.evaluate(summary, state.get("parse_error"),
                                                       state["segments_redacted"], state["transcript_redacted"])
        feedback = None if report.passed else self.d.output_guard.retry_feedback(report, state.get("parse_error"))
        log_event(logger, "output guardrails", passed=report.passed, ungrounded_ratio=report.ungrounded_ratio,
                  issues=len(report.issues), attempt=state.get("attempt"))
        return {"summary": checked.model_dump() if checked else None, "guardrail_report": report.model_dump(),
                "output_passed": report.passed, "feedback": feedback}

    def route_after_output(self, state: PipelineState) -> str:
        if state.get("output_passed") or state.get("attempt", 1) >= self.s.max_summary_attempts:
            return "save"
        return "retry"

    @_stage("save_summary")
    def save_summary(self, state: PipelineState):
        appointment_id, report, passed = state["appointment_id"], state["guardrail_report"], state.get("output_passed", False)
        summary = ClinicalSummary.model_validate(state["summary"]) if state.get("summary") else None
        if summary is None or (not passed and self.s.on_output_guardrail_failure == "skip"):
            # No clinician review exists, so an unverified summary is never stored in the backend by default.
            self.d.local.write(appointment_id, "summary_rejected.json",
                               {"summary": state.get("summary"), "guardrail_report": report})
            return {"summary_saved": False}
        markdown = render_markdown(summary)
        payload = build_summary_payload(summary, markdown, {"model": self.d.llm.model_name, "guardrails_passed": passed,
                                                            "urgent_flags": report.get("urgent_flags", [])})
        self.d.backend.save_summary(appointment_id, payload)
        self.d.local.write(appointment_id, "summary.json", {"markdown": markdown, "summary": summary.model_dump(),
                                                            "guardrail_report": report})
        return {"summary_saved": True}
