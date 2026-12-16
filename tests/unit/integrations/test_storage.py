import httpx
import pytest

from src.core.errors import PermanentError
from src.integrations.storage import LocalCopy, VideoDownloader, parse_s3_location
from src.pipeline.nodes import Pipeline
from tests.fakes import FakeBackend, good, make_deps


def test_parse_s3_location():
    assert parse_s3_location("s3://b/rec/1.mp4") == ("b", "rec/1.mp4")
    assert parse_s3_location("rec/1.mp4", "default") == ("default", "rec/1.mp4")
    assert parse_s3_location("https://b.s3.ap-south-1.amazonaws.com/rec/a%20b.mp4") == ("b", "rec/a b.mp4")
    assert parse_s3_location("https://s3.ap-south-1.amazonaws.com/b/rec/1.mp4") == ("b", "rec/1.mp4")
    assert parse_s3_location("https://b.s3.amazonaws.com/k.mp4?X-Amz-Signature=abc") is None  # pre-signed: plain HTTP
    assert parse_s3_location("https://cdn.example.com/v.mp4") is None
    with pytest.raises(PermanentError):
        parse_s3_location("rec/1.mp4", "")  # bare key but no S3_BUCKET


def test_video_downloader_accepts_any_remote_url_and_resolves_content_type(settings, monkeypatch, tmp_path):
    class _StreamResp:
        status_code = 200
        headers = {"content-type": "video/webm"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def iter_bytes(self, chunk_size):
            yield b"webm-bytes"

    monkeypatch.setattr(httpx, "stream", lambda *args, **kwargs: _StreamResp())
    dl = VideoDownloader(settings.storage)
    out = dl.download("https://cdn.example.com/media/stream?id=42", tmp_path, "video_00")
    assert out.name == "video_00.webm"
    assert out.read_bytes() == b"webm-bytes"


def test_video_downloader_public_s3_https_falls_back_to_http_without_aws_creds(settings, monkeypatch, tmp_path):
    class _NoCredsS3:
        def download(self, bucket, key, dest):
            raise PermanentError("no AWS credentials found")

    class _StreamResp:
        status_code = 200
        headers = {"content-type": "video/mp4"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def iter_bytes(self, chunk_size):
            yield b"mp4-bytes"

    monkeypatch.setattr(httpx, "stream", lambda *args, **kwargs: _StreamResp())
    dl = VideoDownloader(settings.storage, s3=_NoCredsS3())
    out = dl.download("https://mybucket.s3.ap-south-1.amazonaws.com/call.mp4", tmp_path, "video_00")
    assert out.name == "video_00.mp4"
    assert out.read_bytes() == b"mp4-bytes"


def test_fetch_videos_accepts_direct_remote_urls_without_backend_call(settings):
    backend = FakeBackend(error=AssertionError("backend.get_video_refs should not be called"))
    deps, _, _ = make_deps(settings, summaries=[good()], backend=backend)
    pipeline = Pipeline(deps)

    out = pipeline.fetch_videos({
        "appointment_id": "A-9",
        "video_urls": ["https://cdn.example.com/a.mp4", "https://files.example.org/b.webm"],
    })
    assert len(out["video_paths"]) == 2
    assert out["video_paths"][0].endswith("video_00.mp4")
    assert out["video_paths"][1].endswith("video_01.mp4")


def test_local_copy_applies_apt_and_doc_prefixes(tmp_path):
    apt_path = LocalCopy(str(tmp_path), prefix="apt-").write("2138", "summary.json", {"ok": True})
    doc_path = LocalCopy(str(tmp_path), prefix="doc-").write("2138", "document_summary.json", {"ok": True})
    assert apt_path == str(tmp_path / "apt-2138" / "summary.json")
    assert doc_path == str(tmp_path / "doc-2138" / "document_summary.json")
