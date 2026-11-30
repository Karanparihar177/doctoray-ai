"""Downloads a video reference to local disk: S3 (with AWS credentials) or plain HTTP (pre-signed / public URLs).

The backend token is never sent to S3 or to video URLs."""
from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import httpx

from src.core.config import StorageSettings
from src.core.errors import PermanentError, TransientError
from src.integrations.storage.s3 import S3Downloader, parse_s3_location


class VideoDownloader:
    def __init__(self, settings: StorageSettings, s3: S3Downloader | None = None):
        self.default_bucket = settings.s3_bucket
        self.s3 = s3 or S3Downloader(settings.aws_region)

    def download(self, ref: str, dest_dir: Path, stem: str) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        location = parse_s3_location(ref, self.default_bucket)
        if location:
            return self.s3.download(*location, dest_dir / f"{stem}{Path(location[1]).suffix or '.mp4'}")
        return self._download_http(ref, dest_dir / f"{stem}{Path(urlparse(ref).path).suffix or '.mp4'}")

    @staticmethod
    def _download_http(url: str, dest: Path) -> Path:
        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=httpx.Timeout(30, read=300)) as resp:
                if resp.status_code in (401, 403, 404):
                    raise PermanentError(f"video download refused (HTTP {resp.status_code}); is the URL expired?")
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise TransientError(f"video download failed (HTTP {resp.status_code})")
                resp.raise_for_status()
                with dest.open("wb") as fh:
                    for chunk in resp.iter_bytes(1024 * 1024):
                        fh.write(chunk)
        except httpx.HTTPError as exc:
            raise TransientError(f"video download failed: {exc}") from exc
        return dest
