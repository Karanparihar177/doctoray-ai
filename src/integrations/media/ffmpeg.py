"""ffmpeg / ffprobe wrapper: video -> mono 16 kHz audio."""
from __future__ import annotations

import subprocess
from pathlib import Path

from src.core.config import MediaSettings
from src.core.errors import PermanentError

_CODECS = {"flac": ["-c:a", "flac"], "wav": ["-c:a", "pcm_s16le"], "mp3": ["-c:a", "libmp3lame", "-b:a", "64k"],
           # Opus tuned for speech: 64 kbps variable bitrate, "voip" mode (written in an Ogg container)
           "opus": ["-c:a", "libopus", "-b:a", "64k", "-vbr", "on", "-application", "voip"]}


class FfmpegMedia:
    def __init__(self, settings: MediaSettings):
        self.ffmpeg, self.ffprobe = settings.ffmpeg_bin, settings.ffprobe_bin
        self.rate, self.fmt = settings.audio_sample_rate, settings.audio_format

    def _run(self, cmd: list[str], timeout: int = 3600) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True)
        except FileNotFoundError as exc:
            raise PermanentError(f"{cmd[0]} is not installed or not on PATH") from exc
        except subprocess.TimeoutExpired as exc:
            raise PermanentError(f"{cmd[0]} timed out") from exc
        except subprocess.CalledProcessError as exc:
            stderr = exc.stderr or ""
            if "matches no streams" in stderr or "does not contain any stream" in stderr:
                raise PermanentError("the video has no audio track") from exc
            raise PermanentError(f"{cmd[0]} failed: {stderr.strip()[-400:]}") from exc

    def extract_audio(self, video: Path, out: Path) -> Path:
        cmd = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(video),
               "-vn", "-map", "0:a:0", "-ac", "1", "-ar", str(self.rate), *_CODECS[self.fmt], str(out)]
        self._run(cmd)
        return out

    def duration(self, path: Path) -> float:
        if path.suffix == ".flac":  # FLAC headers can be missing/stale; decoding mono 16 kHz audio is cheap
            return self._decoded_duration(path)
        cmd = [self.ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)]
        try:
            return float(self._run(cmd, timeout=60).stdout.strip())
        except ValueError:
            return self._decoded_duration(path)

    def _decoded_duration(self, path: Path) -> float:
        cmd = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path),
               "-f", "null", "-progress", "pipe:1", "-"]
        micros = [int(l.split("=", 1)[1]) for l in self._run(cmd, timeout=600).stdout.splitlines() if l.startswith("out_time_us=")]
        if not micros or micros[-1] <= 0:
            raise PermanentError(f"could not read duration of {path.name}")
        return micros[-1] / 1_000_000
