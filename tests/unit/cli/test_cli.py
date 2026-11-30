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
