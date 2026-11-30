"""Client for your Node.js backend + S3 video download.

ASSUMED CONTRACT (adjust here / in payloads.py / via env if yours differs):
  GET  {BACKEND_BASE_URL}{BACKEND_VIDEOS_PATH}      -> video location(s) for the appointment. Accepted shapes:
         ["s3://bucket/key.mp4", ...]  |  ["https://presigned-url", ...]  |  ["recordings/42/call.mp4", ...]
         [{"url": "..."}, {"path": "..."}, {"key": "..."}]  or any of these wrapped in {"data": ...} / {"videos": ...}
  POST {BACKEND_BASE_URL}{BACKEND_TRANSCRIPT_PATH}  -> stores the transcript (method configurable)
  POST {BACKEND_BASE_URL}{BACKEND_SUMMARY_PATH}     -> stores the summary    (method configurable)
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from urllib.parse import unquote, urlparse

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from summarizer.config import Settings
from summarizer.errors import PermanentError, TransientError

logger = logging.getLogger(__name__)

REF_KEYS = ("url", "signedUrl", "signed_url", "presignedUrl", "presigned_url", "path", "key", "s3Key", "s3_key",
            "videoPath", "video_path", "videoUrl", "video_url", "location")
WRAPPER_KEYS = ("data", "videos", "result", "results", "items")
ORDER_KEYS = ("createdAt", "created_at", "startedAt", "started_at", "order")
_S3_HOST = re.compile(r"^(?:(?P<bucket>.+)\.)?s3[.-](?:(?P<region>[a-z0-9-]+)\.)?amazonaws\.com(?:\.cn)?$")


# ------------------------------------------------------------------ parsing helpers (pure functions)
def extract_refs(data) -> list[str]:
    """Pull video locations out of whatever the backend returned, in the backend's order (or by createdAt)."""
    if isinstance(data, dict):
        for key in WRAPPER_KEYS:
            if key in data:
                return extract_refs(data[key])
        data = [data]
    if isinstance(data, str):
        data = [data]
    items = []
    for i, item in enumerate(data or []):
        ref, order = None, ""
        if isinstance(item, str):
            ref = item
        elif isinstance(item, dict):
            ref = next((item[k] for k in REF_KEYS if isinstance(item.get(k), str) and item[k]), None)
            order = str(next((item[k] for k in ORDER_KEYS if item.get(k) is not None), ""))
        if ref:
            items.append((order, i, ref.strip()))
    items.sort(key=lambda t: (t[0], t[1]))
    return [ref for _, _, ref in items]


def parse_s3_location(ref: str, default_bucket: str = "") -> tuple[str, str] | None:
    """Return (bucket, key) when `ref` should be fetched with AWS credentials, else None (= plain HTTP download).

    - s3://bucket/key                              -> (bucket, key)
    - bare key such as recordings/42/call.mp4      -> (S3_BUCKET, key)
    - unsigned https://bucket.s3.region.amazonaws.com/key -> (bucket, key)  (private bucket, so we sign it ourselves)
    - pre-signed or non-S3 https URLs              -> None
    """
    if ref.startswith("s3://"):
        parsed = urlparse(ref)
        return parsed.netloc, unquote(parsed.path.lstrip("/"))
    if not ref.startswith(("http://", "https://")):
        if not default_bucket:
            raise PermanentError(f"video path '{ref}' has no bucket: set S3_BUCKET or return s3:// / https URLs")
        return default_bucket, ref.lstrip("/")
    parsed = urlparse(ref)
    match = _S3_HOST.match(parsed.hostname or "")
    if match and "X-Amz-Signature" not in parsed.query and "Signature=" not in parsed.query:
        path = unquote(parsed.path.lstrip("/"))
        if match.group("bucket"):  # virtual-hosted style: bucket.s3.region.amazonaws.com/key
            return match.group("bucket"), path
        bucket, _, key = path.partition("/")  # path style: s3.region.amazonaws.com/bucket/key
        return (bucket, key) if key else None
    return None


# ------------------------------------------------------------------------------------- client
class BackendClient:
    def __init__(self, settings: Settings, dry_run: bool = False):
        self.s = settings
        self.base = settings.backend_base_url.rstrip("/")
        self.dry_run = dry_run
        self._s3 = None

    def _headers(self) -> dict[str, str]:
        if not self.s.backend_api_token:
            return {}
        scheme = f"{self.s.backend_auth_scheme} " if self.s.backend_auth_scheme else ""
        return {self.s.backend_auth_header: f"{scheme}{self.s.backend_api_token}"}

    @retry(retry=retry_if_exception_type(TransientError), stop=stop_after_attempt(3),
           wait=wait_exponential(multiplier=2, max=20), reraise=True)
    def _send(self, method: str, path: str, appointment_id: str, what: str, json: dict | None = None):
        url = f"{self.base}{path.format(appointment_id=appointment_id)}"
        try:
            resp = httpx.request(method, url, headers=self._headers(), json=json, timeout=self.s.backend_timeout_seconds)
        except httpx.HTTPError as exc:
            raise TransientError(f"{what}: backend unreachable: {exc}") from exc
        if resp.status_code == 404:
            raise PermanentError(f"{what}: appointment {appointment_id} not found (404)")
        if resp.status_code in (401, 403):
            raise PermanentError(f"{what}: backend rejected the credentials ({resp.status_code})")
        if resp.status_code in (408, 429) or resp.status_code >= 500:
            raise TransientError(f"{what}: backend returned HTTP {resp.status_code}")
        if resp.status_code >= 400:
            raise PermanentError(f"{what}: backend returned HTTP {resp.status_code}: {resp.text[:300]}")
        return resp

    # ---- read
    def get_video_refs(self, appointment_id: str) -> list[str]:
        resp = self._send("GET", self.s.backend_videos_path, appointment_id, "fetch videos")
        refs = extract_refs(resp.json())
        if not refs:
            raise PermanentError(f"appointment {appointment_id} has no video")
        return refs

    def download_video(self, ref: str, dest_dir: Path, stem: str) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        location = parse_s3_location(ref, self.s.s3_bucket)
        if location:
            return self._download_s3(*location, dest_dir / f"{stem}{Path(location[1]).suffix or '.mp4'}")
        dest = dest_dir / f"{stem}{Path(urlparse(ref).path).suffix or '.mp4'}"
        try:
            with httpx.stream("GET", ref, follow_redirects=True, timeout=httpx.Timeout(30, read=300)) as resp:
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

    def _download_s3(self, bucket: str, key: str, dest: Path) -> Path:
        import boto3
        from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError

        if self._s3 is None:
            self._s3 = boto3.client("s3", region_name=self.s.aws_region or None)
        try:
            self._s3.download_file(bucket, key, str(dest))  # multipart + parallel for large recordings
        except NoCredentialsError as exc:
            raise PermanentError("no AWS credentials found (set AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY or use an IAM role)") from exc
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in ("404", "NoSuchKey", "NoSuchBucket", "403", "AccessDenied", "InvalidAccessKeyId", "SignatureDoesNotMatch"):
                raise PermanentError(f"cannot read s3://{bucket}/{key}: {code}") from exc
            raise TransientError(f"S3 error for s3://{bucket}/{key}: {code}") from exc
        except BotoCoreError as exc:
            raise TransientError(f"S3 connection problem: {exc}") from exc
        return dest

    # ---- write
    def save_transcript(self, appointment_id: str, payload: dict) -> None:
        if self.dry_run:
            logger.info("dry-run: transcript not sent to backend")
            return
        self._send(self.s.backend_transcript_method, self.s.backend_transcript_path, appointment_id, "save transcript", payload)

    def save_summary(self, appointment_id: str, payload: dict) -> None:
        if self.dry_run:
            logger.info("dry-run: summary not sent to backend")
            return
        self._send(self.s.backend_summary_method, self.s.backend_summary_path, appointment_id, "save summary", payload)
