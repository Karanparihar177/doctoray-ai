"""
Real-pipeline smoke run for verifying LangSmith traces end-to-end.

Uses a local audio file instead of downloading from S3/HTTP, and a stub backend
so no real appointment server is needed. All other deps are real: Deepgram STT,
Gemini LLM, PII redaction, guardrails.

Usage:
    PYTHONPATH=. python scripts/run_realtime_trace.py
    PYTHONPATH=. python scripts/run_realtime_trace.py --file data/audio/primock57_day1_c01.opus
    PYTHONPATH=. python scripts/run_realtime_trace.py --file data/audio/primock57_day1_c01.opus --id MY-APT-001
"""
from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Must load .env before any src import so LangSmith + provider API keys are set.
load_dotenv(Path(__file__).parent.parent / ".env", override=True)

if os.getenv("LANGSMITH_TRACING", "false").lower() != "true":
    raise SystemExit("LANGSMITH_TRACING is not true in .env — aborting.")

import argparse
import dataclasses
import json
import shutil
import tempfile

from src.core.config import AppSettings, get_settings
from src.pipeline import run
from src.pipeline.container import build_default_deps


# ---------------------------------------------------------------------------
# Minimal stub: copies a local file to dest_dir instead of downloading it.
# ---------------------------------------------------------------------------
class LocalFileDownloader:
    def __init__(self, audio_path: Path):
        self._src = audio_path

    def download(self, ref: str, dest_dir: Path, stem: str) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{stem}{self._src.suffix}"
        shutil.copy2(self._src, dest)
        print(f"  [downloader] copied {self._src.name} → {dest}")
        return dest


# ---------------------------------------------------------------------------
# Stub backend: prints payloads instead of POSTing to the Node.js server.
# ---------------------------------------------------------------------------
class PrintBackend:
    def get_video_refs(self, appointment_id: str) -> list[str]:
        return []  # never called — video_urls is passed directly

    def save_transcript(self, appointment_id, transcript, text, status=1, error_message=None, error=None):
        print(f"\n[backend] save_transcript  segments={len(transcript.get('segments', []))}  "
              f"language={transcript.get('language')}  status={status}")

    def save_summary(self, appointment_id, summary, markdown, meta, status=1, error_message=None, error=None):
        print(f"\n[backend] save_summary  model={meta.get('model')}  "
              f"guardrails_passed={meta.get('guardrails_passed')}  status={status}")
        if summary:
            print(f"          overview: {summary.overview[:120]}...")


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Run pipeline on a local audio file")
    parser.add_argument("--file", default="data/audio/primock57_day1_c01.opus",
                        help="Path to the audio file (relative to repo root)")
    parser.add_argument("--id", default="REALTIME-TEST-001",
                        help="Appointment ID to use for this run")
    args = parser.parse_args()

    audio_path = Path(args.file)
    if not audio_path.exists():
        raise SystemExit(f"Audio file not found: {audio_path}")

    appointment_id = args.id
    print(f"\nAudio file    : {audio_path}")
    print(f"Appointment ID: {appointment_id}")
    print(f"LangSmith proj: {os.getenv('LANGSMITH_PROJECT')}\n")

    settings: AppSettings = get_settings()

    with tempfile.TemporaryDirectory() as tmp:
        # Build real deps (real STT + LLM), then swap downloader and backend.
        deps = build_default_deps(settings, appointment_id)
        deps = dataclasses.replace(
            deps,
            downloader=LocalFileDownloader(audio_path),
            backend=PrintBackend(),
            workdir=Path(tmp) / "work",
        )

        result = run(
            appointment_id,
            settings=settings,
            deps=deps,
            # Pass a placeholder URL so fetch_videos knows there's a file to process.
            video_urls=[str(audio_path.resolve())],
        )

    # ------------------------------------------------------------------ output
    print("\n" + "=" * 60)
    print(f"Status          : {result['status']}")
    print(f"Exit code       : {result['exit_code']}")
    print(f"Transcript saved: {result['transcript_saved']}")
    print(f"Summary saved   : {result['summary_saved']}")
    print(f"Guardrails passed: {result['guardrails_passed']}")
    if result.get("error"):
        print(f"Error           : {result['error']}")
    if result.get("block_reasons"):
        print(f"Block reasons   : {result['block_reasons']}")

    metrics = result.get("metrics", {})
    print(f"\nMetrics:")
    print(f"  Total ms     : {metrics.get('total_ms')}")
    print(f"  LLM tokens   : {metrics.get('llm_tokens')}")
    print(f"  Cost USD     : {metrics.get('cost_usd')}")

    trace_id = result.get("trace_id")
    print(f"\nTrace ID : {trace_id or 'not captured'}")
    print(f"LangSmith: https://smith.langchain.com/ → project '{os.getenv('LANGSMITH_PROJECT')}'\n")


if __name__ == "__main__":
    main()
