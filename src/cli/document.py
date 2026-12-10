"""CLI entrypoint for the document summarization service.

Usage:
  python -m src.cli.document <document_id_or_file_or_url> [--source <path_or_url>] [--dry-run] [--pretty]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.core.config import get_settings
from src.core.logging import setup_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="doctoray-doc-summarizer",
        description="Summarise a clinical document (PDF, image, or text) using the Doctoray LLM pipeline.",
    )
    parser.add_argument("target", help="Document ID (for backend fetch) or a local file path / remote URL")
    parser.add_argument("--source", nargs="+", default=None, help="Optional local file path(s) or remote URL(s)")
    parser.add_argument("--dry-run", action="store_true", help="Do everything except sending data to the backend")
    parser.add_argument("--pretty", action="store_true", help="Indent the JSON result")
    args = parser.parse_args(argv)

    source = args.source
    doc_id = args.target
    if source is None and (args.target.startswith(("http://", "https://", "s3://")) or Path(args.target).is_file()):
        source = [args.target]
        doc_id = Path(args.target.split("?", 1)[0]).stem or "document"

    settings = get_settings()
    setup_logging(settings.log_level)
    try:
        settings.validate_document_runtime(require_backend=not args.dry_run and source is None)
    except RuntimeError as exc:
        print(json.dumps({
            "document_id": doc_id,
            "status": "config_error",
            "exit_code": 4,
            "retryable": False,
            "error": str(exc),
        }))
        return 4

    from src.pipeline.doc_runner import run_document

    result = run_document(doc_id, source=source, settings=settings, dry_run=args.dry_run, include_summary=args.pretty)
    if args.pretty and result.get("summary_markdown"):
        print("\n--- Final Document Summary ---\n" + result["summary_markdown"] + "\n", file=sys.stderr)
    print(json.dumps(result, indent=2 if args.pretty else None, default=str, ensure_ascii=False))
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
