"""Downloads a video reference to local disk: S3 (with AWS credentials) or plain HTTP (any remote video URL).

The backend token is never sent to S3 or to video URLs."""
from __future__ import annotations

import mimetypes
from pathlib import Path
from urllib.parse import urlparse

import httpx

from src.core.config import StorageSettings
from src.core.errors import PermanentError, TransientError
from src.integrations.storage.s3 import S3Downloader, parse_s3_location

_CONTENT_TYPE_EXTS = {
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/quicktime": ".mov",
    "video/x-matroska": ".mkv",
    "video/ogg": ".ogv",
    "video/mpeg": ".mpeg",
}


class VideoDownloader:
    def __init__(self, settings: StorageSettings, s3: S3Downloader | None = None):
        self.default_bucket = settings.s3_bucket
        self.s3 = s3 or S3Downloader(settings.aws_region)

    def download(self, ref: str, dest_dir: Path, stem: str) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        location = parse_s3_location(ref, self.default_bucket)
        if location:
            s3_dest = dest_dir / f"{stem}{Path(location[1]).suffix or '.mp4'}"
            try:
                return self.s3.download(*location, s3_dest)
            except PermanentError as exc:
                # Public S3 HTTPS URLs can still be fetched over HTTP when AWS credentials are absent.
                if ref.startswith(("http://", "https://")) and "no AWS credentials" in str(exc):
                    return self._download_http(ref, dest_dir, stem)
                raise
        return self._download_http(ref, dest_dir, stem)

    @staticmethod
    def _resolve_ext(url: str, content_type: str | None) -> str:
        ext = Path(urlparse(url).path).suffix
        if ext:
            return ext
        mime = (content_type or "").split(";", 1)[0].strip().lower()
        return _CONTENT_TYPE_EXTS.get(mime) or mimetypes.guess_extension(mime) or ".mp4"

    @classmethod
    def _download_http(cls, url: str, dest_dir: Path, stem: str) -> Path:
        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=httpx.Timeout(30, read=300)) as resp:
                if resp.status_code in (401, 403, 404):
                    raise PermanentError(f"video download refused (HTTP {resp.status_code}); is the URL expired?")
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise TransientError(f"video download failed (HTTP {resp.status_code})")
                if 400 <= resp.status_code < 500:
                    raise PermanentError(f"video download rejected (HTTP {resp.status_code})")
                resp.raise_for_status()
                dest = dest_dir / f"{stem}{cls._resolve_ext(url, resp.headers.get('content-type'))}"
                with dest.open("wb") as fh:
                    for chunk in resp.iter_bytes(1024 * 1024):
                        fh.write(chunk)
        except httpx.HTTPError as exc:
            raise TransientError(f"video download failed: {exc}") from exc
        return dest
