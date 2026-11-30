"""Integration: fake Node backend over real HTTP + real video download + real ffmpeg + real PII masking + real graph.
Only the two paid APIs (Deepgram, Gemini) are replaced by fakes. Skipped when ffmpeg is unavailable."""
import json
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from src.core.metrics import RunMetrics
from src.guardrails import InputGuardrails, OutputGuardrails
from src.integrations.backend_api import BackendClient
from src.integrations.media import FfmpegMedia
from src.integrations.storage import LocalCopy, VideoDownloader
from src.pipeline import Deps, run
from src.privacy import PiiRedactor
from tests.fakes import CONSULT, FakeLLM, FakeStt, good

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.fixture()
def node_backend(tmp_path):
    video = tmp_path / "call.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=duration=6:size=160x120:rate=10",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=6", "-shortest", "-c:v", "mpeg4", "-c:a", "aac", str(video)], check=True)
    received = {"auth": [], "posts": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, status, body, ctype="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            received["auth"].append(self.headers.get("Authorization"))
            if self.path == "/api/appointments/55/videos":
                port = self.server.server_address[1]
                self._send(200, json.dumps({"data": [{"url": f"http://127.0.0.1:{port}/files/call.mp4"}]}).encode())
            elif self.path == "/files/call.mp4":
                self._send(200, video.read_bytes(), "video/mp4")
            else:
                self._send(404, b"{}")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received["posts"].append((self.path, body))
            self._send(200, b"{}")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], received
    server.shutdown()


def test_full_run_against_local_http_backend(settings, node_backend):
    port, received = node_backend
    settings.backend.base_url = f"http://127.0.0.1:{port}/api"
    settings.privacy.pii_engine = "presidio"  # the real Presidio + spaCy engine
    metrics = RunMetrics()
    llm = FakeLLM([good()], sink=metrics.record_llm)
    deps = Deps(settings=settings, backend=BackendClient(settings.backend), downloader=VideoDownloader(settings.storage),
                media=FfmpegMedia(settings.media), stt=FakeStt(CONSULT), llm=llm, pii=PiiRedactor("presidio", "en", 0.6),
                input_guard=InputGuardrails(settings.guardrails, llm), output_guard=OutputGuardrails(settings.guardrails, llm),
                metrics=metrics, local=LocalCopy(settings.storage.output_dir), workdir=Path(settings.storage.work_dir) / "it")

    result = run("55", settings=settings, deps=deps)

    assert result["status"] == "completed", result
    assert received["auth"][0] == "Bearer tok"  # bearer token sent to the backend
    paths = [p for p, _ in received["posts"]]
    assert paths == ["/api/appointments/55/transcript", "/api/appointments/55/summary"]
    transcript = received["posts"][0][1]
    assert transcript["durationSeconds"] and "98765 43210" in transcript["transcript"]  # raw transcript to the backend
    assert "98765" not in llm.seen and "<PHONE_NUMBER>" in llm.seen  # masked for the LLM
    assert result["metrics"]["stt"]["audio_seconds"] > 5  # real ffmpeg really produced ~6 s of audio
    assert not (Path(settings.storage.work_dir) / "it").exists()
