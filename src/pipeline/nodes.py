"""The pipeline stages. Each node does one step by calling a module through its interface in `Deps`;
the wiring between nodes lives in graph.py."""
from __future__ import annotations

import functools
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import langsmith as ls

from src.core.errors import PermanentError
from src.core.logging import log_event
from src.pipeline.ports import Deps
from src.pipeline.state import PipelineState
from src.summarization import ClinicalSummary, render_markdown
from src.transcription import Segment, format_transcript

logger = logging.getLogger(__name__)


def _stage(name: str):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(self: "Pipeline", state: PipelineState):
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


class Pipeline:
    def __init__(self, deps: Deps):
        self.d = deps
        self.s = deps.settings
        self.transcript_saved = False  # read by the runner, so a failure after this point is reported accurately

    # ---------------------------------------------------------------- video -> audio -> transcript
    @_stage("fetch_videos")
    def fetch_videos(self, state: PipelineState):
        refs = state.get("video_urls") or self.d.backend.get_video_refs(state["appointment_id"])
        if isinstance(refs, str):
            refs = [refs]
        refs = [str(ref).strip() for ref in refs if str(ref).strip()]
        if not refs:
            raise PermanentError(f"appointment {state['appointment_id']} has no video")
        log_event(logger, "videos found", count=len(refs))
        paths = [str(self.d.downloader.download(ref, self.d.workdir, f"video_{i:02d}")) for i, ref in enumerate(refs)]
        return {"video_paths": paths}

    @_stage("extract_audio")
    def extract_audio(self, state: PipelineState):
        audio_paths, durations = [], []
        for i, video in enumerate(state["video_paths"]):
            out = self.d.media.extract_audio(Path(video), self.d.workdir / f"audio_{i:02d}.{self.s.media.audio_format}")
            durations.append(self.d.media.duration(out))
            audio_paths.append(str(out))
            Path(video).unlink(missing_ok=True)  # video no longer needed once audio is extracted
        total = sum(durations)
        if total < 1:
            raise PermanentError("the video contains no usable audio")
        return {"audio_paths": audio_paths, "audio_durations": durations, "audio_seconds": total}

    @_stage("transcribe")
    def transcribe(self, state: PipelineState):
        language = None if self.s.stt.stt_language.lower() in ("", "auto") else self.s.stt.stt_language
        segments: list[Segment] = []
        detected, offset = None, 0.0
        used_provider, used_model = self.d.stt.name, self.d.stt.model
        price_map = {
            "deepgram": self.s.stt.deepgram_price_per_hour,
            "groq": self.s.stt.groq_price_per_hour,
            "sarvam": self.s.stt.sarvam_price_per_hour,
        }
        for path, duration in zip(state["audio_paths"], state["audio_durations"]):
            with ls.trace(name="stt_transcribe", run_type="tool",
                          inputs={"provider": self.d.stt.name, "model": self.d.stt.model, "audio_seconds": round(duration, 1)}) as rt:
                result = self.d.stt.transcribe(Path(path), language)
                used_provider = result.provider or self.d.stt.name
                used_model = result.model or self.d.stt.model
                cost_usd = round(duration / 3600 * price_map.get(used_provider, self.s.stt.deepgram_price_per_hour), 6)
                rt.end(outputs={"provider": used_provider, "model": used_model,
                                "segments": len(result.segments), "language": result.language,
                                "cost_usd": cost_usd})
            segments += [Segment(x.start + offset, x.end + offset, x.speaker, x.text) for x in result.segments]
            detected = detected or result.language
            offset += duration  # multiple recordings of one appointment are joined in order
        if not segments:
            raise PermanentError("no speech detected in the recording")

        raw = {"provider": used_provider, "model": used_model, "language": detected,
               "duration_seconds": round(state["audio_seconds"], 1), "segments": [asdict(x) for x in segments]}
        raw_path = self.d.workdir / "transcript.raw.json"
        raw_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        price_per_hour = price_map.get(used_provider, self.s.stt.deepgram_price_per_hour)
        self.d.metrics.stt = {
            "provider": used_provider, "model": used_model, "audio_seconds": raw["duration_seconds"],
            "cost_usd": round(state["audio_seconds"] / 3600 * price_per_hour, 6)}
        return {"raw_transcript_path": str(raw_path), "stt_language": detected}

    @_stage("save_transcript")
    def save_transcript(self, state: PipelineState):
        """Persist the RAW transcript right away (backend API + local copy), before any guardrail or LLM step."""
        raw = json.loads(Path(state["raw_transcript_path"]).read_text(encoding="utf-8"))
        text = format_transcript(raw["segments"])
        self.d.backend.save_transcript(state["appointment_id"], raw, text)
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
        if state.get("output_passed") or state.get("attempt", 1) >= self.s.guardrails.max_summary_attempts:
            return "save"
        return "retry"

    @_stage("save_summary")
    def save_summary(self, state: PipelineState):
        appointment_id, report, passed = state["appointment_id"], state["guardrail_report"], state.get("output_passed", False)
        summary = ClinicalSummary.model_validate(state["summary"]) if state.get("summary") else None
        if summary is None or (not passed and self.s.guardrails.on_output_guardrail_failure == "skip"):
            # No clinician review exists, so an unverified summary is never stored in the backend by default.
            self.d.local.write(appointment_id, "summary_rejected.json",
                               {"summary": state.get("summary"), "guardrail_report": report})
            return {"summary_saved": False}
        markdown = render_markdown(summary)
        m = self.d.metrics.to_dict()
        self.d.backend.save_summary(appointment_id, summary, markdown, {
            "model": self.d.llm.model_name, "guardrails_passed": passed, "urgent_flags": report.get("urgent_flags", []), "metrics": m})
        self.d.local.write(appointment_id, "summary.json", {"markdown": markdown, "summary": summary.model_dump(),
                                                            "guardrail_report": report})
        # Emit aggregated cost spans so they appear as named children in LangSmith.
        with ls.trace(name="cost_summary", run_type="chain", inputs={"appointment_id": appointment_id}) as rt:
            rt.end(outputs={
                "stt_summary": m["stt"],
                "llm_summary": {
                    "total_input_tokens": m["llm_tokens"]["input"],
                    "total_output_tokens": m["llm_tokens"]["output"],
                    "cost_usd": m["cost_usd"]["llm"],
                    "calls": m["llm_calls"],
                },
                "cost_metric": {
                    "stt_usd": m["cost_usd"]["stt"],
                    "llm_usd": m["cost_usd"]["llm"],
                    "total_usd": m["cost_usd"]["total"],
                },
            })
        return {"summary_saved": True}
