"""Local copy of the outputs (the second half of 'transcript persistence = both').

Files hold patient data, so the folder is created 0700 and files 0600. Disable with SAVE_LOCAL_COPY=false."""
from __future__ import annotations

import json
import os
from pathlib import Path


class LocalCopy:
    def __init__(self, base_dir: str, enabled: bool = True, prefix: str = ""):
        self.base = Path(base_dir)
        self.enabled = enabled
        self.prefix = prefix

    def write(self, appointment_id: str, name: str, data: dict) -> str | None:
        if not self.enabled:
            return None
        folder = self.base / f"{self.prefix}{appointment_id}"
        folder.mkdir(parents=True, exist_ok=True)
        os.chmod(folder, 0o700)
        path = folder / name
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        os.chmod(path, 0o600)
        return str(path)
