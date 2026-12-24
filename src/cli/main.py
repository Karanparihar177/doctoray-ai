"""Usage:  python -m src <appointment_id> [--dry-run] [--pretty]

stdout: ONE JSON object describing the outcome (easy to parse from Node).   stderr: JSON-lines logs.
Exit codes: 0 completed | 1 failed (see "retryable") | 2 blocked by input guardrails | 3 summary rejected by output
guardrails (not stored) | 4 configuration error.
"""
from __future__ import annotations

import argparse
import json
import sys

from src.core.config import get_settings
from src.core.logging import setup_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="doctoray-summarizer", description="Summarise a doctor-patient appointment video.")
    parser.add_argument("appointment_id")
    parser.add_argument("--dry-run", action="store_true", help="do everything except sending data to the backend")
    parser.add_argument("--pretty", action="store_true", help="indent the JSON result")
    parser.add_argument("--video-url", dest="video_urls", metavar="URL", action="append",
                        help="video/audio URL or local file path; can be repeated for multiple files")
    args = parser.parse_args(argv)

    settings = get_settings()
    setup_logging(settings.log_level)
    try:
        settings.validate_runtime()
    except RuntimeError as exc:
        print(json.dumps({"appointment_id": args.appointment_id, "status": "config_error", "exit_code": 4,
                          "retryable": False, "error": str(exc)}))
        return 4

    from src.pipeline.runner import run  # imported late so a config error is reported without loading heavy libraries

    result = run(args.appointment_id, settings=settings, dry_run=args.dry_run,
                 include_summary=args.pretty, video_urls=args.video_urls or None)
    if args.pretty and result.get("summary_markdown"):
        print("\n--- Final Summary ---\n" + result["summary_markdown"] + "\n", file=sys.stderr)
    print(json.dumps(result, indent=2 if args.pretty else None, default=str, ensure_ascii=False))
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
