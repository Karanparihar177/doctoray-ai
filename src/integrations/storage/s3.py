"""S3 location parsing and authenticated download (AWS credentials from the standard chain)."""
from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote, urlparse

from src.core.errors import PermanentError, TransientError

_S3_HOST = re.compile(r"^(?:(?P<bucket>.+)\.)?s3[.-](?:(?P<region>[a-z0-9-]+)\.)?amazonaws\.com(?:\.cn)?$")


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


class S3Downloader:
    def __init__(self, region: str = ""):
        self.region = region
        self._client = None

    def download(self, bucket: str, key: str, dest: Path) -> Path:
        import boto3
        from botocore.config import Config
        from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError

        if self._client is None:
            self._client = boto3.client(
                "s3",
                region_name=self.region or None,
                config=Config(connect_timeout=15, read_timeout=60, retries={"max_attempts": 3, "mode": "standard"}),
            )
        try:
            self._client.download_file(bucket, key, str(dest))  # multipart + parallel for large recordings
        except NoCredentialsError as exc:
            raise PermanentError("no AWS credentials found (set AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY or use an IAM role)") from exc
        except ClientError as exc:
            err = exc.response.get("Error", {})
            code = str(err.get("Code", ""))
            msg = str(err.get("Message", "")).strip()
            detail = f"{code} ({msg})" if msg and msg != code else code
            print(exc)
            if code in ("404", "NoSuchKey", "NoSuchBucket", "403", "AccessDenied", "InvalidAccessKeyId", "SignatureDoesNotMatch"):
                raise PermanentError(f"cannot read s3://{bucket}/{key}: {detail}") from exc
            raise TransientError(f"S3 error for s3://{bucket}/{key}: {detail}") from exc
        except BotoCoreError as exc:
            raise TransientError(f"S3 connection problem: {exc}") from exc
        return dest
