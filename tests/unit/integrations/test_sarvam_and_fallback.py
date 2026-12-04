import json
from pathlib import Path

import pytest
from langchain_core.runnables import Runnable
from sarvamai.core.api_error import ApiError

from src.core.config import SttSettings
from src.core.errors import PermanentError, TransientError
from src.integrations.stt import DeepgramStt, FallbackStt, GroqStt, SarvamStt, build_stt_provider


class _FakeJob:
    def __init__(self, output_payload: dict, job_state: str = "Completed", failed_msg: str | None = None):
        self._payload = output_payload
        self._job_state = job_state
        self._failed_msg = failed_msg
        self.uploaded = []
        self.started = False

    def upload_files(self, file_paths, timeout=60.0):
        self.uploaded.extend(file_paths)
        return True

    def start(self):
        self.started = True

    def wait_until_complete(self, poll_interval=5, timeout=600):
        class _Status:
            def __init__(self, state):
                self.job_state = state

        return _Status(self._job_state)

    def get_file_results(self):
        if self._failed_msg:
            return {"successful": [], "failed": [{"error_message": self._failed_msg}]}
        return {"successful": [], "failed": []}

    def download_outputs(self, output_dir: str):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        (Path(output_dir) / "audio.json").write_text(json.dumps(self._payload), encoding="utf-8")
        return True


class _FakeSpeechToTextJobClient:
    def __init__(self, job: _FakeJob | None = None, error: Exception | None = None):
        self.job = job
        self.error = error
        self.last_kwargs = None

    def create_job(self, **kwargs):
        self.last_kwargs = kwargs
        if self.error:
            raise self.error
        return self.job


class _FakeSarvamClient:
    def __init__(self, job: _FakeJob | None = None, error: Exception | None = None):
        self.speech_to_text_job = _FakeSpeechToTextJobClient(job=job, error=error)


def test_sarvam_diarized_parsing(tmp_path):
    audio = tmp_path / "consult.opus"
    audio.write_bytes(b"opus-bytes")
    payload = {
        "transcript": "Hello doctor I have fever",
        "language_code": "hi-IN",
        "diarized_transcript": {
            "entries": [
                {"speaker_id": "SPEAKER_00", "transcript": " Hello doctor ", "start_time_seconds": 0.1, "end_time_seconds": 1.5},
                {"speaker_id": "SPEAKER_01", "transcript": "I have fever", "start_time_seconds": 1.8, "end_time_seconds": 3.2},
            ]
        },
    }
    client = _FakeSarvamClient(job=_FakeJob(payload))
    stt = SarvamStt(SttSettings(sarvam_api_key="sk-test", sarvam_model="saaras:v4"), client=client)

    assert isinstance(stt.as_runnable(), Runnable)
    res = stt.transcribe(audio, None)
    assert res.provider == "sarvam"
    assert res.model == "saaras:v4"
    assert res.language == "hi-IN"
    assert [(s.speaker, s.text, s.start, s.end) for s in res.segments] == [
        ("SPEAKER_00", "Hello doctor", 0.1, 1.5),
        ("SPEAKER_01", "I have fever", 1.8, 3.2),
    ]
    assert client.speech_to_text_job.last_kwargs["language_code"] == "unknown"
    assert client.speech_to_text_job.last_kwargs["input_audio_codec"] == "opus"
    assert client.speech_to_text_job.last_kwargs["with_diarization"] is True


def test_sarvam_language_mapping_and_plain_fallback(tmp_path):
    audio = tmp_path / "consult.flac"
    audio.write_bytes(b"flac")
    payload = {"transcript": "Plain transcript only", "language_code": "en-IN"}
    client = _FakeSarvamClient(job=_FakeJob(payload))
    stt = SarvamStt(SttSettings(sarvam_api_key="sk-test"), client=client)

    res = stt.transcribe(audio, "en")
    assert client.speech_to_text_job.last_kwargs["language_code"] == "en-IN"
    assert [(s.speaker, s.text) for s in res.segments] == [(None, "Plain transcript only")]


def test_sarvam_auth_error_is_permanent(tmp_path):
    audio = tmp_path / "consult.flac"
    audio.write_bytes(b"flac")
    client = _FakeSarvamClient(error=ApiError(status_code=401, body="Unauthorized"))
    stt = SarvamStt(SttSettings(sarvam_api_key="bad"), client=client)

    with pytest.raises(PermanentError):
        stt.transcribe(audio, None)


def test_fallback_stt_uses_sarvam_when_deepgram_fails(tmp_path):
    audio = tmp_path / "consult.flac"
    audio.write_bytes(b"flac")

    class _FailingPrimary:
        name = "deepgram"
        model = "nova-3"

        def transcribe(self, a, lang):
            raise TransientError("Deepgram HTTP 503")

    payload = {
        "language_code": "en-IN",
        "diarized_transcript": {
            "entries": [{"speaker_id": "SPEAKER_00", "transcript": "Fallback worked", "start_time_seconds": 0.0, "end_time_seconds": 2.0}]
        },
    }
    sarvam = SarvamStt(SttSettings(sarvam_api_key="sk-test", sarvam_model="saaras:v4"), client=_FakeSarvamClient(job=_FakeJob(payload)))
    stt = FallbackStt(_FailingPrimary(), sarvam)

    assert isinstance(stt.as_runnable(), Runnable)
    res = stt.transcribe(audio, None)
    assert res.provider == "sarvam"
    assert res.model == "saaras:v4"
    assert [s.text for s in res.segments] == ["Fallback worked"]


def test_build_stt_provider_selection():
    all_three = build_stt_provider(SttSettings(deepgram_api_key="dg", groq_api_key="gq", sarvam_api_key="sv"))
    assert isinstance(all_three, FallbackStt)
    assert isinstance(all_three.primary, DeepgramStt)
    assert [type(p) for p in all_three.fallbacks] == [GroqStt, SarvamStt]

    dg_sv = build_stt_provider(SttSettings(deepgram_api_key="dg", groq_api_key="", sarvam_api_key="sv"))
    assert isinstance(dg_sv, FallbackStt)
    assert isinstance(dg_sv.primary, DeepgramStt)
    assert [type(p) for p in dg_sv.fallbacks] == [SarvamStt]

    only_dg = build_stt_provider(SttSettings(deepgram_api_key="dg", groq_api_key="", sarvam_api_key=""))
    assert isinstance(only_dg, DeepgramStt)

    only_gq = build_stt_provider(SttSettings(deepgram_api_key="", groq_api_key="gq", sarvam_api_key=""))
    assert isinstance(only_gq, GroqStt)

    only_sv = build_stt_provider(SttSettings(deepgram_api_key="", groq_api_key="", sarvam_api_key="sv"))
    assert isinstance(only_sv, SarvamStt)


def test_groq_whisper_parsing(monkeypatch, tmp_path):
    import httpx

    audio = tmp_path / "consult.flac"
    audio.write_bytes(b"flac-bytes")
    body = {
        "language": "english",
        "duration": 6.4,
        "text": "Hello doctor. I have fever.",
        "segments": [
            {"start": 0.0, "end": 2.5, "text": " Hello doctor. "},
            {"start": 2.6, "end": 6.4, "text": "I have fever."},
        ],
    }

    class _Resp:
        status_code = 200
        text = ""

        def json(self):
            return body

        def raise_for_status(self):
            pass

    seen = {}

    def _fake_post(url, headers, data, files, timeout):
        seen.update(url=url, headers=headers, data=data)
        return _Resp()

    monkeypatch.setattr(httpx, "post", _fake_post)
    stt = GroqStt(SttSettings(groq_api_key="gq-test", groq_model="whisper-large-v3-turbo"))
    assert isinstance(stt.as_runnable(), Runnable)

    res = stt.transcribe(audio, "en-IN")
    assert res.provider == "groq"
    assert res.model == "whisper-large-v3-turbo"
    assert res.language == "english"
    assert [(s.start, s.end, s.speaker, s.text) for s in res.segments] == [
        (0.0, 2.5, None, "Hello doctor."),
        (2.6, 6.4, None, "I have fever."),
    ]
    assert seen["data"]["language"] == "en"
    assert seen["data"]["response_format"] == "verbose_json"


def test_three_tier_fallback_deepgram_then_groq_then_sarvam(monkeypatch, tmp_path):
    import httpx

    audio = tmp_path / "consult.flac"
    audio.write_bytes(b"flac-bytes")

    class _FailDeepgram:
        name = "deepgram"
        model = "nova-3"

        def transcribe(self, a, lang):
            raise TransientError("Deepgram HTTP 503")

    class _FailGroq:
        name = "groq"
        model = "whisper-large-v3-turbo"

        def transcribe(self, a, lang):
            raise TransientError("Groq HTTP 429")

    # 1. Deepgram fails -> Groq succeeds (Sarvam is NOT called)
    class _Resp:
        status_code = 200
        text = ""

        def json(self):
            return {"language": "en", "duration": 2.0, "segments": [{"start": 0.0, "end": 2.0, "text": "Groq handled it"}]}

        def raise_for_status(self):
            pass

    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: _Resp())
    groq = GroqStt(SttSettings(groq_api_key="gq-test"))
    sarvam_called = []

    class _TrackSarvam:
        name = "sarvam"
        model = "saaras:v4"

        def transcribe(self, a, lang):
            sarvam_called.append(True)
            raise AssertionError("Sarvam should not be called when Groq succeeds")

    chain1 = FallbackStt(_FailDeepgram(), [groq, _TrackSarvam()])
    res1 = chain1.transcribe(audio, None)
    assert res1.provider == "groq"
    assert [s.text for s in res1.segments] == ["Groq handled it"]
    assert sarvam_called == []

    # 2. Deepgram fails AND Groq fails -> Sarvam succeeds
    payload = {
        "language_code": "en-IN",
        "diarized_transcript": {
            "entries": [{"speaker_id": "SPEAKER_00", "transcript": "Sarvam handled it", "start_time_seconds": 0.0, "end_time_seconds": 2.0}]
        },
    }
    sarvam = SarvamStt(SttSettings(sarvam_api_key="sv-test", sarvam_model="saaras:v4"), client=_FakeSarvamClient(job=_FakeJob(payload)))
    chain2 = FallbackStt(_FailDeepgram(), [_FailGroq(), sarvam])
    res2 = chain2.transcribe(audio, None)
    assert res2.provider == "sarvam"
    assert [s.text for s in res2.segments] == ["Sarvam handled it"]
