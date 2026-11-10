from __future__ import annotations

import logging
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from clipmaker.errors import ClipError
from clipmaker.progress import clip_percent, parse_ffmpeg_progress_line

logger = logging.getLogger(__name__)

DURATION_RE = re.compile(
    r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?),\s*start:\s*(-?\d+(?:\.\d+)?)",
)
VIDEO_RE = re.compile(
    r"Video:.*?(\d{2,5})x(\d{2,5}).*?(\d+(?:\.\d+)?)\s*fps",
)
AUDIO_RE = re.compile(r"Stream #\d+:\d+(?:\[[^\]]*\])?(?:\([^)]*\))?: Audio:")


@dataclass(frozen=True)
class MediaInfo:
    width: int
    height: int
    duration: float
    fps: float
    has_audio: bool
    start_time: float


def resolve_ffmpeg(explicit: str | None, root: Path | None = None) -> str:
    if explicit:
        path = Path(explicit)
        if path.is_file():
            return str(path)
        found = shutil.which(explicit)
        if found:
            return found
        raise ClipError("ffmpeg не найден")
    if root is not None:
        bundled = root / "assets" / "bin" / "ffmpeg"
        if bundled.is_file():
            return str(bundled)
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
    except Exception as exc:
        raise ClipError("ffmpeg не найден") from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def _clock_to_seconds(hours: str, minutes: str, seconds: str) -> float:
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def parse_ffmpeg_probe(stderr: str) -> MediaInfo:
    duration_match = DURATION_RE.search(stderr)
    video_match = VIDEO_RE.search(stderr)
    if not duration_match or not video_match:
        raise ClipError("не прочитал видео")
    return MediaInfo(
        width=int(video_match.group(1)),
        height=int(video_match.group(2)),
        duration=_clock_to_seconds(*duration_match.group(1, 2, 3)),
        fps=float(video_match.group(3)),
        has_audio=AUDIO_RE.search(stderr) is not None,
        start_time=float(duration_match.group(4)),
    )


def probe_media(ffmpeg: str, path: Path) -> MediaInfo:
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return parse_ffmpeg_probe(proc.stderr)
    except ClipError:
        logger.warning("probe failed: %s", proc.stderr[-500:])
        raise


def run_ffmpeg(
    cmd: list[str],
    timeout: float,
    on_progress: Callable[[float], None] | None = None,
    duration: float | None = None,
) -> None:
    if on_progress is None:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            raise ClipError("таймаут ffmpeg") from exc
        if proc.returncode != 0:
            detail = _tail(proc.stderr)
            logger.warning("ffmpeg failed: %s", proc.stderr[-2000:])
            raise ClipError(detail or "ffmpeg")
        return
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    stderr_parts: list[str] = []

    def _read_stderr() -> None:
        if process.stderr is not None:
            stderr_parts.append(process.stderr.read())

    reader = threading.Thread(target=_read_stderr)
    reader.start()
    deadline = time.monotonic() + timeout
    assert process.stdout is not None
    try:
        for line in process.stdout:
            if time.monotonic() > deadline:
                process.kill()
                raise ClipError("таймаут ffmpeg")
            seconds = parse_ffmpeg_progress_line(line)
            if seconds is None or not duration:
                continue
            try:
                on_progress(clip_percent(seconds, duration))
            except Exception:
                logger.exception("ffmpeg progress")
        code = process.wait(timeout=30)
    except subprocess.TimeoutExpired as exc:
        process.kill()
        raise ClipError("таймаут ffmpeg") from exc
    finally:
        reader.join(timeout=5)
    if code != 0:
        detail = _tail("".join(stderr_parts))
        logger.warning("ffmpeg failed: %s", "".join(stderr_parts)[-2000:])
        raise ClipError(detail or "ffmpeg")


def extract_pcm(ffmpeg: str, source: Path, start: float, duration: float) -> tuple[bytes, float]:
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-ss",
        f"{max(0.0, start):.3f}",
        "-t",
        f"{duration:.3f}",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ClipError("таймаут ffmpeg") from exc
    if proc.returncode != 0 or not proc.stdout:
        raise ClipError(_tail(proc.stderr.decode("utf-8", "replace")) or "нет звука")
    seconds = len(proc.stdout) / 2 / 16000
    return proc.stdout, seconds


def extract_frame(ffmpeg: str, source: Path, dest: Path, at: float = 0.4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-ss",
        f"{max(0.0, at):.3f}",
        "-frames:v",
        "1",
        "-q:v",
        "3",
        str(dest),
    ]
    run_ffmpeg(cmd, timeout=120)
    if not dest.is_file():
        raise ClipError("не получил кадр")


def extract_frames(ffmpeg: str, source: Path, dest_dir: Path, count: int = 8) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    info = probe_media(ffmpeg, source)
    count = max(2, min(count, 10))
    fps = count / max(info.duration, 0.25)
    pattern = dest_dir / "f%02d.jpg"
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-vf",
        f"fps={fps:.4f}",
        "-frames:v",
        str(count),
        "-q:v",
        "3",
        str(pattern),
    ]
    run_ffmpeg(cmd, timeout=180)
    frames = sorted(dest_dir.glob("f*.jpg"))
    if not frames:
        raise ClipError("не получил кадр")
    return frames


def _tail(text: str) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return ""
    return lines[-1][:200]
