"""Full pipeline test from the very beginning: appointment id -> backend -> video -> Opus audio -> transcript -> summary.

It runs the SAME production stages as `python -m src <appointment_id>` (pipeline/nodes.py), one at a time with a
readable report, so you can verify every step end to end. Results are written to ./output/<appointment_id>/.

By default NOTHING is written to the backend (it only reads the video list). Add --save-to-backend to also PATCH the
transcript and summary, exactly like production.

Run from the repository root with the virtual environment active:

    python -m src.scripts.run_appointment 12345
    python -m src.scripts.run_appointment 12345 --keep-media          # keep the downloaded video + Opus audio
    python -m src.scripts.run_appointment 12345 --save-to-backend     # also store results in the backend

# Needs in .env: BACKEND_BASE_URL + BACKEND_API_TOKEN, DEEPGRAM_API_KEY, GEMINI_API_KEY, and AWS credentials
#   (env vars, ~/.aws profile or IAM role) when the backend returns S3 paths instead of pre-signed URLs.
# Privacy: video URLs are never printed (they may be pre-signed); output/<id>/ holds the raw transcript.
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
from src.core.logging import appointment_id_var, setup_logging
from src.core.metrics import RunMetrics
from src.guardrails import InputGuardrails, LlmGroundednessJudge, LlmInputScreen, OutputGuardrails
from src.integrations.backend_api import BackendClient, build_summary_payload, build_transcript_payload
from src.integrations.llm import build_llm_provider
from src.integrations.media import FfmpegMedia
from src.integrations.storage import LocalCopy, VideoDownloader
from src.integrations.stt import build_stt_provider
from src.pipeline import Deps
from src.pipeline.nodes import Pipeline
from src.privacy import PiiRedactor
from src.scripts.all_scripts import EXIT, finish, step_input_guardrails, step_save, step_summarize
from src.summarization import SummarizationService

STEPS = 7  # fetch, download, audio, transcribe, save transcript, guardrails + summary, save summary


def _mb(path: Path) -> str:
    return f"{path.stat().st_size / (1024 * 1024):.1f} MB"


# --------------------------------------------------------------------------
# Backend wrapper
# --------------------------------------------------------------------------

class RecordingBackend:
    """Real backend client that also saves every JSON body it would send to output/<id>/backend_*_payload.json.

    With --save-to-backend the bodies are really sent; otherwise the client runs in dry-run mode (read-only)."""

    def __init__(self, client: BackendClient, store: LocalCopy):
        self.client, self.store = client, store

    def get_video_refs(self, appointment_id):  # a real GET on the backend
        return self.client.get_video_refs(appointment_id)

    def save_transcript(self, appointment_id, transcript, text, status=1, error_message=None, error=None):
        self.store.write(appointment_id, "backend_transcript_payload.json", build_transcript_payload(
            transcript, text, status=status, error_message=error_message, error=error))
        self.client.save_transcript(appointment_id, transcript, text,
                                    status=status, error_message=error_message, error=error)  # no-op in dry-run

    def save_summary(self, appointment_id, summary, markdown, meta, status=1, error_message=None, error=None):
        self.store.write(appointment_id, "backend_summary_payload.json", build_summary_payload(
            summary, markdown, meta, status=status, error_message=error_message, error=error))
        self.client.save_summary(appointment_id, summary, markdown, meta,
                                 status=status, error_message=error_message, error=error)  # no-op in dry-run


# --------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------

def check_config(settings: AppSettings) -> None:
    """Fail early with a clear message instead of a 401 halfway through."""
    try:
        settings.validate_runtime()  # backend URL, Deepgram and Gemini keys
    except RuntimeError as exc:
        raise PipelineError(str(exc)) from None


def build_pipeline(settings: AppSettings, appointment_id: str, save_to_backend: bool) -> tuple[Pipeline, RunMetrics, Path]:
    """Wire the real production modules (same as pipeline/container.py), plus local copies of every output."""
    out_dir = Path(settings.storage.output_dir) / appointment_id
    workdir = out_dir / "media"  # downloaded video + extracted audio; deleted at the end unless --keep-media
    workdir.mkdir(parents=True, exist_ok=True)

    metrics = RunMetrics(settings.llm.gemini_price_input_per_m, settings.llm.gemini_price_output_per_m,
                         settings.stt.deepgram_price_per_hour)
    llm = build_llm_provider(settings.llm, usage_sink=metrics.record_llm)
    store = LocalCopy(settings.storage.output_dir, enabled=True, prefix="apt-")  # always keep files: this is a verification run
    deps = Deps(
        settings=settings,
        backend=RecordingBackend(BackendClient(settings.backend, dry_run=not save_to_backend), store),
        downloader=VideoDownloader(settings.storage),
        media=FfmpegMedia(settings.media),
        stt=build_stt_provider(settings.stt),
        llm=SummarizationService(llm, settings.llm.summary_language),
        pii=PiiRedactor(settings.privacy.pii_engine, settings.privacy.pii_languages, settings.privacy.pii_score_threshold),
        input_guard=InputGuardrails(settings.guardrails, LlmInputScreen(llm)),
        output_guard=OutputGuardrails(settings.guardrails, LlmGroundednessJudge(llm)),
        metrics=metrics, local=store, workdir=workdir,
    )
    return Pipeline(deps), metrics, out_dir


# --------------------------------------------------------------------------
# Steps 1-5 (video side). Steps 6-7 are shared with all_scripts.py.
# --------------------------------------------------------------------------

def step_fetch_and_download(pipeline: Pipeline, state: dict) -> dict:
    """Steps 1-2: ask the backend for the appointment's recordings, then download each one (S3 or HTTPS)."""
    print(f"\n[1/{STEPS}] Fetching recordings for appointment {state['appointment_id']} from the backend ...")
    print(f"[2/{STEPS}] Downloading ...")
    state |= pipeline.fetch_videos(state)  # production stage: get_video_refs + download
    for path in map(Path, state["video_paths"]):
        print(f"      {path.name}  {_mb(path)}")
    return state


def step_extract_audio(pipeline: Pipeline, state: dict) -> dict:
    """Step 3: ffmpeg turns each video into mono Opus audio (format set by AUDIO_FORMAT / --audio-format)."""
    print(f"[3/{STEPS}] Converting to {pipeline.s.media.audio_format} audio with ffmpeg ...")
    state |= pipeline.extract_audio(state)  # production stage; raises if there is no usable audio
    for path, seconds in zip(map(Path, state["audio_paths"]), state["audio_durations"]):
        print(f"      {path.name}  {seconds / 60:.1f} min  {_mb(path)}")
    return state


def step_transcribe(pipeline: Pipeline, state: dict) -> dict:
    """Step 4: Deepgram transcribes every audio file; several recordings are joined in order."""
    print(f"[4/{STEPS}] Transcribing {state['audio_seconds'] / 60:.1f} min with Deepgram {pipeline.s.stt.deepgram_model} ...")
    state |= pipeline.transcribe(state)
    return state


def step_save_transcript(pipeline: Pipeline, state: dict, out_dir: Path, save_to_backend: bool) -> dict:
    """Step 5: store the RAW transcript (backend only with --save-to-backend) + a readable copy locally."""
    where = "backend + output/" if save_to_backend else "output/ only (dry run)"
    print(f"[5/{STEPS}] Saving transcript to {where} ...")
    state |= pipeline.save_transcript(state)
    transcript = json.loads((out_dir / "transcript.json").read_text(encoding="utf-8"))
    (out_dir / "transcript.txt").write_text(transcript["text"] + "\n", encoding="utf-8")  # "[mm:ss] SPEAKER_n: ..."
    speakers = sorted({seg["speaker"] for seg in transcript["segments"] if seg["speaker"]})
    print(f"      {len(transcript['segments'])} segments, speakers {speakers}, language {transcript['language']}")
    return state


# --------------------------------------------------------------------------
# Command
# --------------------------------------------------------------------------

def run(appointment_id: str, save_to_backend: bool, keep_media: bool, audio_format: str) -> int:
    """Execute the whole pipeline linearly and return its exit code."""
    settings = get_settings()
    settings.media.audio_format = audio_format  # this run only; production uses AUDIO_FORMAT from .env
    check_config(settings)
    appointment_id_var.set(appointment_id)  # tags every log line with the appointment id

    pipeline, metrics, out_dir = build_pipeline(settings, appointment_id, save_to_backend)
    state: dict = {"appointment_id": appointment_id}
    try:
        state = step_fetch_and_download(pipeline, state)
        state = step_extract_audio(pipeline, state)
        state = step_transcribe(pipeline, state)
        state = step_save_transcript(pipeline, state, out_dir, save_to_backend)

        # 6. input guardrails; a blocked transcript is never summarized
        state = step_input_guardrails(pipeline, state, out_dir, label=f"[6/{STEPS}]")
        if state["blocked"]:
            finish(state, metrics, out_dir, "blocked")
            return EXIT["blocked"]

        # 6-7. summary + output guardrails (one retry), then save
        state = step_summarize(pipeline, state, label=f"[6/{STEPS}]")
        state = step_save(pipeline, state, label=f"[7/{STEPS}]")
        status = "completed" if state["summary_saved"] else "rejected"
        finish(state, metrics, out_dir, status)
        if save_to_backend and status == "completed":
            print("Backend:  transcript and summary saved")
        elif not save_to_backend:
            print("Backend:  nothing sent (dry run); see backend_*_payload.json for what would be sent")
        return EXIT[status]
    finally:
        if keep_media:
            print(f"Media:    kept in {pipeline.d.workdir}/")
        else:
            shutil.rmtree(pipeline.d.workdir, ignore_errors=True)  # video/audio never outlive the run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Doctoray AI full pipeline test for one appointment.")
    parser.add_argument("appointment_id", help="Appointment id as used by the backend")
    parser.add_argument("--save-to-backend", action="store_true", help="Also PATCH transcript + summary to the backend")
    parser.add_argument("--keep-media", action="store_true", help="Keep downloaded video and audio in output/<id>/media/")
    parser.add_argument("--audio-format", default="opus", choices=["opus", "flac", "wav", "mp3"], help="Default: opus")
    parser.add_argument("--verbose", action="store_true", help="Show JSON logs on stderr")
    args = parser.parse_args(argv)
    setup_logging("INFO" if args.verbose else "WARNING")  # logs go to stderr; the readable report goes to stdout

    try:
        return run(str(args.appointment_id), args.save_to_backend, args.keep_media, args.audio_format)
    except PipelineError as exc:  # expected problems: no video, bad credentials, provider errors ...
        print(f"\nError: {exc}", file=sys.stderr)
        return EXIT["error"]


if __name__ == "__main__":
    sys.exit(main())
