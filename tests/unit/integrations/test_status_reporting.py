import httpx

from src.core.errors import PermanentError, TransientError
from src.integrations.backend_api import BackendClient, build_summary_payload, build_transcript_payload
from src.pipeline.runner import _report_failure
from src.summarization import DocumentSummary
from tests.fakes import FakeBackend, good, make_deps


def test_payloads_include_numeric_status_and_error_fields():
    t_ok = build_transcript_payload({"segments": []}, "hello")
    assert t_ok["status"] == 1
    assert "errorMessage" not in t_ok and "error" not in t_ok

    err = {"type": "TransientError", "message": "STT down", "retryable": True}
    t_fail = build_transcript_payload({"segments": []}, "", status=2, error_message="STT down", error=err)
    assert t_fail["status"] == 2
    assert t_fail["errorMessage"] == "STT down"
    assert t_fail["error"] == err

    s_ok = build_summary_payload(good(), "# Summary", {"model": "gemini"})
    assert s_ok["status"] == 1
    assert s_ok["summaryJson"] is not None
    assert "errorMessage" not in s_ok and "error" not in s_ok

    s_fail = build_summary_payload(None, "", {"model": "gemini"}, status=2, error_message="LLM down", error=err)
    assert s_fail["status"] == 2
    assert s_fail["summaryJson"] is None
    assert s_fail["errorMessage"] == "LLM down"
    assert s_fail["error"] == err


def test_backend_client_sends_status_1_and_2(settings, monkeypatch):
    sent = []

    class _Resp:
        status_code = 200
        text = "{}"

        def json(self):
            return {}

    def _fake_request(method, url, headers=None, json=None, timeout=None):
        sent.append((url, json))
        return _Resp()

    monkeypatch.setattr(httpx, "request", _fake_request)
    client = BackendClient(settings.backend)

    client.save_transcript("10", {"segments": []}, "hi")
    client.save_summary("10", good(), "# md", {"model": "gemini"})
    assert sent[0][1]["status"] == 1
    assert sent[1][1]["status"] == 1

    err_obj = {"type": "PermanentError", "message": "boom", "retryable": False}
    client.save_transcript("10", {"segments": []}, "", status=2, error_message="boom", error=err_obj)
    client.save_summary("10", None, "", {"model": "gemini"}, status=2, error_message="boom", error=err_obj)
    doc_sum = DocumentSummary(document_type="lab_report", overview="Normal CBC.")
    client.save_document_summary("D-10", doc_sum, "# doc", {"model": "gemini"})
    assert sent[2][1]["status"] == 2 and sent[2][1]["errorMessage"] == "boom" and sent[2][1]["error"] == err_obj
    assert sent[3][1]["status"] == 2 and sent[3][1]["errorMessage"] == "boom" and sent[3][1]["error"] == err_obj
    assert sent[4][0].endswith("/D-10") and sent[4][1]["status"] == 1 and sent[4][1]["documentType"] == "lab_report"


def test_report_failure_routes_to_transcript_or_summary(settings):
    deps, backend, _ = make_deps(settings, summaries=[good()])

    err1 = {"type": "PermanentError", "message": "no speech", "retryable": False}
    _report_failure(deps, "A-1", transcript_saved=False, error_message="no speech", error_obj=err1)
    assert len(backend.transcripts) == 1 and backend.summaries == []
    assert backend.transcripts[0][1]["status"] == 2
    assert backend.transcripts[0][1]["errorMessage"] == "no speech"
    assert backend.transcripts[0][1]["error"] == err1

    err2 = {"type": "TransientError", "message": "LLM timeout", "retryable": True}
    _report_failure(deps, "A-1", transcript_saved=True, error_message="LLM timeout", error_obj=err2)
    assert len(backend.summaries) == 1
    assert backend.summaries[0][1]["status"] == 2
    assert backend.summaries[0][1]["errorMessage"] == "LLM timeout"
    assert backend.summaries[0][1]["error"] == err2
