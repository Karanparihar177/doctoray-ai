"""Readable transcript text: "[mm:ss] SPEAKER_0: ..." per segment."""
from __future__ import annotations


def format_transcript(segments: list[dict]) -> str:
    lines = []
    for s in segments:
        mm, ss = divmod(int(s["start"]), 60)
        who = f"{s['speaker']}: " if s.get("speaker") else ""
        lines.append(f"[{mm:02d}:{ss:02d}] {who}{s['text']}")
    return "\n".join(lines)
