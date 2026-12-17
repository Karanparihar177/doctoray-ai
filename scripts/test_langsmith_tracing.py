"""
Smoke-test for LangSmith tracing.

Runs the full pipeline with fakes (no real network, no ffmpeg, no paid APIs)
and verifies that node-level traces appear in LangSmith.

Usage:
    python scripts/test_langsmith_tracing.py

Requires .env to have LANGSMITH_TRACING=true, LANGSMITH_API_KEY, LANGSMITH_PROJECT set.
"""
from __future__ import annotations

# Load .env BEFORE any src imports so LangSmith SDK picks up the env vars.
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env", override=True)

# Verify LangSmith is enabled before wasting time running the pipeline.
if os.getenv("LANGSMITH_TRACING", "false").lower() != "true":
    raise SystemExit("LANGSMITH_TRACING is not set to true in .env — aborting.")
if not os.getenv("LANGSMITH_API_KEY"):
    raise SystemExit("LANGSMITH_API_KEY is missing in .env — aborting.")

import sys
import tempfile
import time

import langsmith

from src.core.config import (
    AppSettings, BackendSettings, GuardrailSettings, LlmSettings,
    PrivacySettings, StorageSettings, SttSettings,
)
from src.pipeline import run

# Add repo root to path so tests.fakes is importable.
sys.path.insert(0, str(Path(__file__).parent.parent))
from tests.fakes import good, make_deps as setup


def main():
    print(f"\nProject : {os.getenv('LANGSMITH_PROJECT')}")
    print("Running pipeline with fakes...\n")

    with tempfile.TemporaryDirectory() as tmp:
        settings = AppSettings(
            backend=BackendSettings(base_url="http://backend.test/api", api_token="tok"),
            storage=StorageSettings(work_dir=str(Path(tmp) / "work"), output_dir=str(Path(tmp) / "output")),
            stt=SttSettings(deepgram_api_key="fake-dg", deepgram_price_per_hour=0.26),
            llm=LlmSettings(gemini_api_key="fake-gm", gemini_price_input_per_m=0.3, gemini_price_output_per_m=2.5),
            privacy=PrivacySettings(pii_engine="regex"),
            guardrails=GuardrailSettings(min_transcript_words=20),
        )

        deps, _, _ = setup(settings, summaries=[good()])
        result = run("TRACE-TEST-001", settings=settings, deps=deps)

    # ------------------------------------------------------------------ results
    print(f"Status    : {result['status']}")
    print(f"Exit code : {result['exit_code']}")
    trace_id = result.get("trace_id")
    print(f"Trace ID  : {trace_id or 'not captured'}")

    # Give LangSmith a moment to ingest the runs before querying.
    print("\nWaiting 5 s for LangSmith ingestion...")
    time.sleep(5)

    # ------------------------------------------------------------------ verify
    # collect_runs() returns a LangChain-internal ID, not a LangSmith SDK run ID.
    # Query recent runs in the project by run_name instead.
    client = langsmith.Client()
    project = os.getenv("LANGSMITH_PROJECT", "default")

    try:
        recent = list(client.list_runs(
            project_name=project,
            filter='eq(name, "appointment_summary")',
            limit=1,
        ))
    except Exception as exc:
        print(f"\n[ERROR] Could not list runs from LangSmith: {exc}")
        return

    if not recent:
        print("\n[WARN] No runs found in LangSmith — tracing may not be working.")
        return

    top = recent[0]
    print(f"\nTop-level run : {top.name}  (id={top.id})")

    try:
        children = list(client.list_runs(project_name=project, trace_id=top.trace_id))
    except Exception as exc:
        print(f"[ERROR] Could not fetch child runs: {exc}")
        return

    child_names = [r.name for r in children if r.id != top.id]
    print(f"Child runs    : {child_names or '(none — nodes not traced)'}")

    expected = {"fetch_videos", "extract_audio", "transcribe", "save_transcript",
                "input_guardrails", "summarise", "output_guardrails", "save_summary"}
    found = set(child_names) & expected
    missing = expected - set(child_names)

    print(f"\nExpected nodes : {sorted(expected)}")
    print(f"Found          : {sorted(found)}")
    if missing:
        print(f"Missing        : {sorted(missing)}")
    else:
        print("All nodes are traced!")

    print(f"\nOpen in LangSmith: https://smith.langchain.com/ → project '{project}' → run '{top.id}'")


if __name__ == "__main__":
    main()
