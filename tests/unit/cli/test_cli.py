import json


def test_cli_reports_config_error_as_json(monkeypatch, capsys):
    from src.cli import main
    from src.core.config import get_settings

    for var in ("BACKEND_BASE_URL", "DEEPGRAM_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(var, "")
    get_settings.cache_clear()
    assert main(["123"]) == 4
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "config_error" and "BACKEND_BASE_URL" in out["error"]
    get_settings.cache_clear()


def test_cli_pretty_includes_summary_for_appointment_and_document(monkeypatch, capsys):
    from src.cli import document as doc_cli
    from src.cli import main as appt_cli
    from src.core.config import get_settings

    monkeypatch.setenv("BACKEND_BASE_URL", "http://backend.test/api")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg")
    monkeypatch.setenv("GEMINI_API_KEY", "gm")
    get_settings.cache_clear()

    def _fake_run(aid, *, settings=None, deps=None, dry_run=False, video_urls=None, include_summary=False):
        res = {"appointment_id": aid, "status": "completed", "exit_code": 0}
        if include_summary:
            res["summary"] = {"overview": "Appt overview"}
            res["summary_markdown"] = "## Overview\nAppt overview"
        return res

    def _fake_doc_run(did, *, source=None, settings=None, deps=None, dry_run=False, include_summary=False):
        res = {"document_id": did, "status": "completed", "exit_code": 0}
        if include_summary:
            res["summary"] = {"overview": "Doc overview"}
            res["summary_markdown"] = "## Overview (lab_report)\nDoc overview"
        return res

    import src.pipeline.doc_runner as doc_runner
    import src.pipeline.runner as appt_runner
    monkeypatch.setattr(appt_runner, "run", _fake_run)
    monkeypatch.setattr(doc_runner, "run_document", _fake_doc_run)

    # Without --pretty: compact single-line JSON, no summary
    assert appt_cli(["10"]) == 0
    cap = capsys.readouterr()
    assert "\n  " not in cap.out and "summary" not in json.loads(cap.out)

    # With --pretty: indented JSON + summary + stderr Final Summary log
    assert appt_cli(["10", "--pretty"]) == 0
    cap = capsys.readouterr()
    assert "\n  " in cap.out
    assert json.loads(cap.out)["summary"]["overview"] == "Appt overview"
    assert "Final Summary" in cap.err and "Appt overview" in cap.err

    # Document CLI with --pretty
    assert doc_cli.main(["D-10", "--source", "lab.txt", "--pretty"]) == 0
    cap = capsys.readouterr()
    assert "\n  " in cap.out
    assert json.loads(cap.out)["summary"]["overview"] == "Doc overview"
    assert "Final Document Summary" in cap.err and "Doc overview" in cap.err
    get_settings.cache_clear()
