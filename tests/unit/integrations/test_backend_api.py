import json

import httpx
import pytest

from src.core.errors import PermanentError, TransientError
from src.integrations.backend_api import BackendClient, extract_refs
from tests.fakes import good


def test_extract_refs_handles_common_shapes():
    assert extract_refs(["a.mp4", "b.mp4"]) == ["a.mp4", "b.mp4"]
    assert extract_refs({"data": [{"url": "https://x/1.mp4"}, {"key": "k/2.mp4"}]}) == ["https://x/1.mp4", "k/2.mp4"]
    assert extract_refs({"videoPath": "k.mp4"}) == ["k.mp4"]
    assert extract_refs({"videos": [{"path": "late", "createdAt": "2"}, {"path": "early", "createdAt": "1"}]}) == ["early", "late"]
    assert extract_refs({"data": []}) == []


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
    assert BackendClient(settings.backend).get_video_refs("42") == ["s3://b/k.mp4"]
    # URL is built from BACKEND_VIDEOS_PATH default: /appointments/get-appointment-recordings/{appointment_id}
    assert calls[0][1] == "http://backend.test/api/appointments/get-appointment-recordings/42"
    assert calls[0][2] == {"Authorization": "Bearer tok"}


def test_backend_error_mapping_and_retries(settings, monkeypatch):
    calls = []
    patch_http(monkeypatch, [Resp(404, {})], calls)
    with pytest.raises(PermanentError, match="not found"):
        BackendClient(settings.backend).get_video_refs("1")
    patch_http(monkeypatch, [Resp(503), Resp(503), Resp(200, ["k.mp4"])], calls := [])
    assert BackendClient(settings.backend).get_video_refs("1") == ["k.mp4"] and len(calls) == 3  # transient: retried
    patch_http(monkeypatch, [Resp(500)] * 3, calls := [])
    with pytest.raises(TransientError):
        BackendClient(settings.backend).get_video_refs("1")
    patch_http(monkeypatch, [Resp(200, [])], [])
    with pytest.raises(PermanentError, match="no video"):
        BackendClient(settings.backend).get_video_refs("1")


def test_save_endpoints_use_configured_method_and_dry_run(settings, monkeypatch):
    settings.backend.summary_method = "PUT"
    settings.backend.transcript_method = "POST"  # override default (PATCH) to test explicit POST
    calls = []
    patch_http(monkeypatch, [Resp(200, {}), Resp(200, {})], calls)
    BackendClient(settings.backend).save_summary("7", good(), "x", {})
    BackendClient(settings.backend).save_transcript("7", {"segments": []}, "y")
    assert [c[0] for c in calls] == ["PUT", "POST"] and "7" in calls[0][1] and "summary" in calls[0][1]
    calls.clear()
    BackendClient(settings.backend, dry_run=True).save_summary("7", good(), "x", {})
    assert calls == []


def test_auth_header_can_be_customised(settings):
    settings.backend.auth_header, settings.backend.auth_scheme = "x-api-key", ""
    assert BackendClient(settings.backend)._headers() == {"x-api-key": "tok"}
