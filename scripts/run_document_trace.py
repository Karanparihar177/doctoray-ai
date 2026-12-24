"""
Real-pipeline smoke run for the document summarization pipeline.

Uses a local file instead of fetching from backend, and a stub backend
so no real server is needed. All other deps are real: Gemini LLM, PII
redaction, guardrails.

Usage:
    PYTHONPATH=. python scripts/run_document_trace.py
    PYTHONPATH=. python scripts/run_document_trace.py --file docs/01-plan.pdf
    PYTHONPATH=. python scripts/run_document_trace.py --file docs/01-plan.pdf --id MY-DOC-001
"""
from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env", override=True)

if os.getenv("LANGSMITH_TRACING", "false").lower() != "true":
    raise SystemExit("LANGSMITH_TRACING is not true in .env — aborting.")

import argparse
import dataclasses
import json

from src.core.config import AppSettings, get_settings
from src.pipeline.doc_nodes import build_default_doc_deps
from src.pipeline.doc_runner import run_document


class PrintBackend:
    """Stub backend: prints payloads instead of POSTing to the server."""

    def get_document_refs(self, document_id: str) -> list[str]:
        return []  # never called — source is passed directly

    def save_document_summary(
        self, document_id, summary, markdown, meta,
        status=1, error_message=None, error=None,
    ):
        from src.integrations.backend_api.payloads import build_document_summary_payload
        payload = build_document_summary_payload(
            summary, markdown, meta, status=status,
            error_message=error_message, error=error,
        )
        print(f"\n{'='*60}")
        print(f"DOCUMENT SUMMARY PAYLOAD  (document_id={document_id})")
        print(f"{'='*60}")
        print(json.dumps(payload, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="Run document pipeline on a local file")
    parser.add_argument("--file", default="docs/01-plan.pdf",
                        help="Path to the document file (relative to repo root)")
    parser.add_argument("--id", default="DOC-TRACE-001",
                        help="Document ID to use for this run")
    args = parser.parse_args()

    doc_path = Path(args.file)
    if not doc_path.exists():
        raise SystemExit(f"Document file not found: {doc_path}")

    document_id = args.id
    print(f"\nDocument file  : {doc_path}")
    print(f"Document ID    : {document_id}")
    print(f"LangSmith proj : {os.getenv('LANGSMITH_PROJECT')}\n")

    settings: AppSettings = get_settings()
    deps = build_default_doc_deps(settings, document_id)
    deps = dataclasses.replace(deps, backend=PrintBackend())

    result = run_document(
        document_id,
        source=str(doc_path.resolve()),
        settings=settings,
        deps=deps,
        include_summary=True,
    )

    print("\n" + "=" * 60)
    print(f"Status           : {result['status']}")
    print(f"Exit code        : {result['exit_code']}")
    print(f"Summary saved    : {result['summary_saved']}")
    print(f"Guardrails passed: {result['guardrails_passed']}")
    print(f"Document type    : {result.get('document_type')}")
    if result.get("error"):
        print(f"Error            : {result['error']}")
    if result.get("block_reasons"):
        print(f"Block reasons    : {result['block_reasons']}")
    if result.get("urgent_flags"):
        print(f"Urgent flags     : {result['urgent_flags']}")

    metrics = result.get("metrics", {})
    print(f"\nMetrics:")
    print(f"  Total ms       : {metrics.get('total_ms')}")
    print(f"  LLM tokens     : {metrics.get('llm_tokens')}")
    print(f"  Cost USD       : {metrics.get('cost_usd')}")

    print(f"\nTrace ID  : {result.get('trace_id') or 'not captured'}")
    print(f"LangSmith : https://smith.langchain.com/ → project '{os.getenv('LANGSMITH_PROJECT')}'\n")


if __name__ == "__main__":
    main()
