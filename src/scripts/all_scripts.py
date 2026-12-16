"""Local test runner: audio file -> transcript -> guardrails -> summary, step by step, without the Node backend.

It runs the SAME production stages as the real pipeline (pipeline/nodes.py), only starting from a local audio file
instead of an appointment video, and writing results to ./output/<name>/ instead of the backend.

Run from the repository root with the virtual environment active (needs DEEPGRAM_API_KEY and GEMINI_API_KEY in .env):

    python -m src.scripts.all_scripts run        --input data/audio/primock57_day1_c01.opus
    python -m src.scripts.all_scripts transcribe --input data/audio/primock57_day1_c01.opus
    python -m src.scripts.all_scripts summarize  --name primock57_day1_c01

# run:        transcribe + summarize in one go (calls Deepgram AND Gemini).
# transcribe: Deepgram only. Saves output/<name>/transcript.json + transcript.txt.
# summarize:  Gemini only, re-using the saved transcript (no new Deepgram cost). Handy for tuning prompts/guardrails.
# Options:    --language en (Deepgram code, default from STT_LANGUAGE), --name (default: input file name), --verbose.
# Output:     output/<name>/ (git-ignored; contains the raw transcript, so treat it as patient data).
# Exit codes: 0 summary passed | 1 error | 2 blocked by input guardrails | 3 summary rejected by output guardrails.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from src.core.config import AppSettings, get_settings
from src.core.errors import PipelineError
from src.core.logging import setup_logging
from src.core.metrics import RunMetrics
from src.guardrails import InputGuardrails, LlmGroundednessJudge, LlmInputScreen, OutputGuardrails
from src.integrations.backend_api import build_summary_payload, build_transcript_payload
from src.integrations.llm import build_llm_provider
from src.integrations.media import FfmpegMedia
from src.integrations.storage import LocalCopy
from src.integrations.stt import build_stt_provider
from src.pipeline import Deps
from src.pipeline.nodes import Pipeline
from src.privacy import PiiRedactor
from src.summarization import SummarizationService

EXIT = {"completed": 0, "error": 1, "blocked": 2, "rejected": 3}


# --------------------------------------------------------------------------
# Stand-ins for the parts of the real pipeline we skip locally
# --------------------------------------------------------------------------

class LocalBackend:
    """Replaces the Node.js backend: instead of sending, it saves the exact JSON bodies the backend would receive."""

    def __init__(self, store: LocalCopy):
        self.store = store

    def get_video_refs(self, appointment_id):  # never called: we start from audio, not from an appointment
        raise PipelineError("local runs start from an audio file")

    def save_transcript(self, appointment_id, transcript, text, status=1, error_message=None, error=None):
        self.store.write(appointment_id, "backend_transcript_payload.json", build_transcript_payload(
            transcript, text, status=status, error_message=error_message, error=error))

    def save_summary(self, appointment_id, summary, markdown, meta, status=1, error_message=None, error=None):
        self.store.write(appointment_id, "backend_summary_payload.json", build_summary_payload(
            summary, markdown, meta, status=status, error_message=error_message, error=error))


class NoDownloader:
    """Video download is not needed when we already have the audio file."""

    def download(self, ref, dest_dir, stem):
        raise PipelineError("local runs start from an audio file")


# --------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------

def check_keys(settings: AppSettings, need_stt: bool, need_llm: bool) -> None:
    """Fail early with a clear message instead of a provider 401 halfway through."""
    missing = [name for name, needed, value in (
        ("DEEPGRAM_API_KEY, GROQ_API_KEY, or SARVAM_API_KEY",
         need_stt,
         settings.stt.deepgram_api_key or settings.stt.groq_api_key or settings.stt.sarvam_api_key),
        ("GEMINI_API_KEY or GROQ_API_KEY", need_llm, settings.llm.gemini_api_key or settings.llm.groq_llm_api_key),
    ) if needed and not value]
    if missing:
        raise PipelineError(f"missing in .env: {', '.join(missing)}")


def build_pipeline(settings: AppSettings, name: str) -> tuple[Pipeline, RunMetrics, Path]:
    """Wire the real modules together, like pipeline/container.py, but with the local stand-ins above."""
    out_dir = Path(settings.storage.output_dir) / name
    workdir = out_dir / ".work"  # scratch space for the raw transcript; deleted at the end
    workdir.mkdir(parents=True, exist_ok=True)

    metrics = RunMetrics(settings.llm.gemini_price_input_per_m, settings.llm.gemini_price_output_per_m,
                         settings.stt.deepgram_price_per_hour)
    llm = (
        build_llm_provider(settings.llm, usage_sink=metrics.record_llm)
        if (settings.llm.gemini_api_key or settings.llm.groq_llm_api_key)
        else None
    )
    store = LocalCopy(settings.storage.output_dir, enabled=True, prefix="apt-")  # always keep files: this is a test run
    deps = Deps(
        settings=settings, backend=LocalBackend(store), downloader=NoDownloader(), media=FfmpegMedia(settings.media),
        stt=build_stt_provider(settings.stt),
        llm=SummarizationService(llm, settings.llm.summary_language) if llm else None,
        pii=PiiRedactor(settings.privacy.pii_engine, settings.privacy.pii_languages, settings.privacy.pii_score_threshold),
        input_guard=InputGuardrails(settings.guardrails, LlmInputScreen(llm) if llm else None),
        output_guard=OutputGuardrails(settings.guardrails, LlmGroundednessJudge(llm) if llm else None),
        metrics=metrics, local=store, workdir=workdir,
    )
    return Pipeline(deps), metrics, out_dir


# --------------------------------------------------------------------------
# Steps (each one calls a production stage from pipeline/nodes.py)
# --------------------------------------------------------------------------

def step_transcribe(pipeline: Pipeline, audio: Path, name: str, out_dir: Path) -> dict:
    """Audio -> Deepgram -> output/<name>/transcript.json (+ readable transcript.txt)."""
    if not audio.is_file():
        raise PipelineError(f"audio file not found: {audio}")
    duration = pipeline.d.media.duration(audio)  # ffprobe; also used for the Deepgram cost estimate
    print(f"\n[1/4] Transcribing {audio.name} ({duration / 60:.1f} min) with Deepgram {pipeline.s.stt.deepgram_model} ...")

    # The real pipeline reaches this point after download + ffmpeg; we hand it the audio directly.
    state = {"appointment_id": name, "audio_paths": [str(audio)], "audio_durations": [duration], "audio_seconds": duration}
    state |= pipeline.transcribe(state)
    state |= pipeline.save_transcript(state)  # writes transcript.json + the backend payload (locally)

    transcript = json.loads((out_dir / "transcript.json").read_text(encoding="utf-8"))
    (out_dir / "transcript.txt").write_text(transcript["text"] + "\n", encoding="utf-8")
    speakers = sorted({s["speaker"] for s in transcript["segments"] if s["speaker"]})
    print(f"      {len(transcript['segments'])} segments, speakers {speakers}, language {transcript['language']}")
    return state


def step_load_transcript(out_dir: Path, name: str) -> dict:
    """Re-use a transcript saved by an earlier `transcribe` run, so Deepgram is not called (or paid) again."""
    path = out_dir / "transcript.json"
    if not path.is_file():
        raise PipelineError(f"no saved transcript at {path}: run the `transcribe` step first")
    print(f"\n[1/4] Using saved transcript {path}")
    return {"appointment_id": name, "raw_transcript_path": str(path)}


def step_input_guardrails(pipeline: Pipeline, state: dict, out_dir: Path, label: str = "[2/4]") -> dict:
    """Mask PII, then screen for prompt injection / off-topic / unsafe content. Only masked text goes to Gemini."""
    print(f"{label} Input guardrails (PII masking + screening) ...")
    state |= pipeline.input_guardrails(state)
    (out_dir / "transcript_masked.txt").write_text(state["transcript_redacted"] + "\n", encoding="utf-8")
    print(f"      PII masked: {state['pii_counts'] or 'none'}")
    if state["blocked"]:
        print(f"      BLOCKED: {state['block_reasons']}")
    return state


def step_summarize(pipeline: Pipeline, state: dict, label: str = "[3/4]") -> dict:
    """Gemini summary -> output guardrails; on failure, retry once with the problems as feedback (same as the graph)."""
    while True:
        print(f"{label} Summarizing with {pipeline.d.llm.model_name} (attempt {state.get('attempt', 0) + 1}) ...")
        state |= pipeline.summarise(state)
        state |= pipeline.output_guardrails(state)
        report = state["guardrail_report"]
        print(f"      guardrails passed: {report['passed']}  (ungrounded ratio {report['ungrounded_ratio']})")
        if pipeline.route_after_output(state) == "save":
            return state


def step_save(pipeline: Pipeline, state: dict, label: str = "[4/4]") -> dict:
    """Write summary.json / summary.md (or summary_rejected.json), exactly as the real save stage decides."""
    print(f"{label} Saving results ...")
    state |= pipeline.save_summary(state)
    return state


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def finish(state: dict, metrics: RunMetrics, out_dir: Path, status: str) -> dict:
    """Write run_report.json, print the summary and a short result, return the result dict."""
    summary_file = out_dir / "summary.json"
    if status == "completed" and summary_file.is_file():
        markdown = json.loads(summary_file.read_text(encoding="utf-8"))["markdown"]
        (out_dir / "summary.md").write_text(markdown + "\n", encoding="utf-8")
        print("\n" + "=" * 80 + "\n" + markdown + "\n" + "=" * 80)

    report = state.get("guardrail_report") or {}
    result = {
        "status": status,
        "block_reasons": state.get("block_reasons") if state.get("blocked") else None,
        "guardrails_passed": report.get("passed"),
        "guardrail_issues": report.get("issues", []),
        "urgent_flags": report.get("urgent_flags", []),
        "pii_counts": state.get("pii_counts"),
        "metrics": metrics.to_dict(),
    }
    (out_dir / "run_report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    m = result["metrics"]
    print(f"\nStatus:   {status}")
    if result["guardrail_issues"]:
        print("Issues:   " + "\n          ".join(f"[{i['severity']}] {i['message']}" for i in result["guardrail_issues"][:10]))
    if result["urgent_flags"]:
        print(f"Urgent:   {result['urgent_flags']}")
    print(f"Time:     {m['total_ms'] / 1000:.1f} s  {m['stage_ms']}")
    print(f"Tokens:   {m['llm_tokens']}   Cost: ${m['cost_usd']['total']} (stt ${m['cost_usd']['stt']}, llm ${m['cost_usd']['llm']})")
    print(f"Files:    {out_dir}/  ->  {', '.join(sorted(p.name for p in out_dir.iterdir() if not p.name.startswith('.')))}")
    return result


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def run(command: str, audio: Path | None, name: str, language: str | None) -> int:
    """Execute one command linearly and return its exit code."""
    settings = get_settings()
    if language:
        settings.stt.stt_language = language  # override STT_LANGUAGE for this run only
    check_keys(settings, need_stt=command in ("run", "transcribe"), need_llm=command in ("run", "summarize"))

    pipeline, metrics, out_dir = build_pipeline(settings, name)
    try:
        # 1. transcript: fresh from Deepgram, or the one saved earlier
        state = step_transcribe(pipeline, audio, name, out_dir) if audio else step_load_transcript(out_dir, name)
        if command == "transcribe":
            print(f"\nTranscript saved: {out_dir / 'transcript.txt'}")
            return EXIT["completed"]

        # 2. input guardrails; a blocked transcript is never summarized
        state = step_input_guardrails(pipeline, state, out_dir)
        if state["blocked"]:
            finish(state, metrics, out_dir, "blocked")
            return EXIT["blocked"]

        # 3. + 4. summary with output guardrails, then save
        state = step_save(pipeline, step_summarize(pipeline, state))
        status = "completed" if state["summary_saved"] else "rejected"
        finish(state, metrics, out_dir, status)
        return EXIT[status]
    finally:
        shutil.rmtree(pipeline.d.workdir, ignore_errors=True)  # scratch files never outlive the run


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Doctoray AI local test: audio -> transcript -> summary, no backend.")
    commands = parser.add_subparsers(dest="command", required=True)

    for cmd, help_text in (("run", "Transcribe and summarize an audio file"), ("transcribe", "Transcribe only (Deepgram)")):
        p = commands.add_parser(cmd, help=help_text)
        p.add_argument("--input", type=Path, required=True, help="Audio file: opus, flac, wav, mp3, m4a")
        p.add_argument("--name", help="Output folder name (default: input file name without extension)")
        p.add_argument("--language", help="Deepgram language code, e.g. en (default: STT_LANGUAGE from .env)")
        p.add_argument("--verbose", action="store_true", help="Show JSON logs on stderr")

    p = commands.add_parser("summarize", help="Summarize a transcript saved by an earlier run (Gemini only)")
    p.add_argument("--name", required=True, help="Folder name under output/ that holds transcript.json")
    p.add_argument("--verbose", action="store_true", help="Show JSON logs on stderr")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    setup_logging("INFO" if args.verbose else "WARNING")  # logs go to stderr; the readable report goes to stdout

    audio = getattr(args, "input", None)
    name = args.name or audio.stem
    try:
        return run(args.command, audio, name, getattr(args, "language", None))
    except PipelineError as exc:  # expected problems: missing key, bad audio, provider rejected the request ...
        print(f"\nError: {exc}", file=sys.stderr)
        return EXIT["error"]


if __name__ == "__main__":
    sys.exit(main())
