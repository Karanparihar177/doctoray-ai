import json
from pathlib import Path

import httpx
import pytest

from summarizer.backend import BackendClient, extract_refs, parse_s3_location
from summarizer.errors import PermanentError, TransientError
from summarizer.stt import DeepgramStt


def test_extract_refs_handles_common_shapes():
    assert extract_refs(["a.mp4", "b.mp4"]) == ["a.mp4", "b.mp4"]
    assert extract_refs({"data": [{"url": "https://x/1.mp4"}, {"key": "k/2.mp4"}]}) == ["https://x/1.mp4", "k/2.mp4"]
    assert extract_refs({"videoPath": "k.mp4"}) == ["k.mp4"]
    assert extract_refs({"videos": [{"path": "late", "createdAt": "2"}, {"path": "early", "createdAt": "1"}]}) == ["early", "late"]
    assert extract_refs({"data": []}) == []


def test_parse_s3_location():
    assert parse_s3_location("s3://b/rec/1.mp4") == ("b", "rec/1.mp4")
    assert parse_s3_location("rec/1.mp4", "default") == ("default", "rec/1.mp4")
    assert parse_s3_location("https://b.s3.ap-south-1.amazonaws.com/rec/a%20b.mp4") == ("b", "rec/a b.mp4")
    assert parse_s3_location("https://s3.ap-south-1.amazonaws.com/b/rec/1.mp4") == ("b", "rec/1.mp4")
    assert parse_s3_location("https://b.s3.amazonaws.com/k.mp4?X-Amz-Signature=abc") is None  # pre-signed: plain HTTP
    assert parse_s3_location("https://cdn.example.com/v.mp4") is None
    with pytest.raises(PermanentError):
        parse_s3_location("rec/1.mp4", "")  # bare key but no S3_BUCKET


class Resp:
    def __init__(self, status, body=None):
        self.status_code, self._body, self.text = status, body, json.dumps(body)

    def json(self):
        return self._body


def patch_http(monkeypatch, responses, calls):
    def fake(method, url, headers=None, json=None, timeout=None):
        calls.append((method, url, headers, json))
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(httpx, "request", fake)
    monkeypatch.setattr(BackendClient._send.retry, "sleep", lambda s: None)  # no real waiting between retries


def test_backend_reads_videos_and_sends_auth(settings, monkeypatch):
    calls = []
    patch_http(monkeypatch, [Resp(200, {"data": ["s3://b/k.mp4"]})], calls)
    assert BackendClient(settings).get_video_refs("42") == ["s3://b/k.mp4"]
    assert calls[0][1] == "http://backend.test/api/appointments/42/videos"
    assert calls[0][2] == {"Authorization": "Bearer tok"}


def test_backend_error_mapping_and_retries(settings, monkeypatch):
    calls = []
    patch_http(monkeypatch, [Resp(404, {})], calls)
    with pytest.raises(PermanentError, match="not found"):
        BackendClient(settings).get_video_refs("1")
    patch_http(monkeypatch, [Resp(503), Resp(503), Resp(200, ["k.mp4"])], calls := [])
    assert BackendClient(settings).get_video_refs("1") == ["k.mp4"] and len(calls) == 3  # transient: retried
    patch_http(monkeypatch, [Resp(500)] * 3, calls := [])
    with pytest.raises(TransientError):
        BackendClient(settings).get_video_refs("1")
    patch_http(monkeypatch, [Resp(200, [])], [])
    with pytest.raises(PermanentError, match="no video"):
        BackendClient(settings).get_video_refs("1")


def test_save_endpoints_use_configured_method_and_dry_run(settings, monkeypatch):
    settings.backend_summary_method = "PUT"
    calls = []
    patch_http(monkeypatch, [Resp(200, {}), Resp(200, {})], calls)
    BackendClient(settings).save_summary("7", {"summary": "x"})
    BackendClient(settings).save_transcript("7", {"transcript": "y"})
    assert [c[0] for c in calls] == ["PUT", "POST"] and calls[0][1].endswith("/appointments/7/summary")
    calls.clear()
    BackendClient(settings, dry_run=True).save_summary("7", {})
    assert calls == []


def test_auth_header_can_be_customised(settings):
    settings.backend_auth_header, settings.backend_auth_scheme = "x-api-key", ""
    assert BackendClient(settings)._headers() == {"x-api-key": "tok"}


def test_deepgram_parsing(settings, monkeypatch, tmp_path):
    body = {"metadata": {"duration": 9.5}, "results": {"channels": [{"detected_language": "hi"}], "utterances": [
        {"start": 0.1, "end": 2.0, "speaker": 0, "transcript": " Namaste "}, {"start": 2.0, "end": 4.0, "speaker": 1, "transcript": "Hello"}]}}

    class R:
        status_code = 200
        text = ""
        def json(self): return body
        def raise_for_status(self): pass

    seen = {}
    monkeypatch.setattr(httpx, "post", lambda url, params, headers, content, timeout: seen.update(params=params) or R())
    audio = tmp_path / "a.flac"
    audio.write_bytes(b"x")
    res = DeepgramStt(settings).transcribe(audio, None)
    assert [(s.speaker, s.text) for s in res.segments] == [("SPEAKER_0", "Namaste"), ("SPEAKER_1", "Hello")]
    assert res.language == "hi" and seen["params"]["detect_language"] == "true" and seen["params"]["diarize"] == "true"
    DeepgramStt(settings).transcribe(audio, "en")
    assert seen["params"]["language"] == "en"


def test_cli_reports_config_error_as_json(monkeypatch, capsys):
    from summarizer.__main__ import main
    from summarizer.config import get_settings

    for var in ("BACKEND_BASE_URL", "DEEPGRAM_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(var, "")
    get_settings.cache_clear()
    assert main(["123"]) == 4
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "config_error" and "BACKEND_BASE_URL" in out["error"]
    get_settings.cache_clear()
