import httpx

from src.integrations.stt import DeepgramStt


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
    res = DeepgramStt(settings.stt).transcribe(audio, None)
    assert [(s.speaker, s.text) for s in res.segments] == [("SPEAKER_0", "Namaste"), ("SPEAKER_1", "Hello")]
    assert res.language == "hi" and seen["params"]["detect_language"] == "true" and seen["params"]["diarize"] == "true"
    DeepgramStt(settings.stt).transcribe(audio, "en")
    assert seen["params"]["language"] == "en"
