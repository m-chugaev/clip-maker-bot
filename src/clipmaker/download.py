from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from clipmaker.errors import ClipError
from clipmaker.progress import parse_ytdlp_percent
from clipmaker.timeparse import format_ts

logger = logging.getLogger(__name__)

VIDEO_FORMAT = "bv*[height<=1080][vcodec^=avc1]+ba/bv*[height<=1080]+ba/b[height<=1080]/b"
AUDIO_FORMAT = "Audio_Only/worstaudio/bestaudio"
MEDIA_SUFFIXES = {".mp4", ".mkv", ".webm", ".m4a", ".mp3", ".aac", ".wav"}
PROGRESS_TEMPLATE = "download:%(progress._percent_str)s"
STALL_TIMEOUT = 120.0


def section_timeout(seconds: float) -> float:
    return max(300.0, 20.0 * max(0.0, seconds))


@dataclass(frozen=True)
class VodMeta:
    video_id: str
    duration: float
    channel: str
    height: int


@dataclass(frozen=True)
class SectionDownload:
    path: Path
    padded_start: float
    padded_end: float
    trim_start: float
    duration: float


def yt_dlp_argv(python: str, ffmpeg: str) -> list[str]:
    location = (ffmpeg or "").strip()
    if not location:
        raise ClipError("ffmpeg не найден")
    return [python, "-m", "yt_dlp", "--ffmpeg-location", location]


def section_download_command(
    python: str,
    url: str,
    start: float,
    end: float,
    output_template: str,
    pad: float,
    tail: float,
    vod_duration: float | None = None,
    audio_only: bool = False,
    *,
    ffmpeg: str,
    progress: bool = False,
) -> tuple[list[str], float, float]:
    if end <= start:
        raise ClipError("пустой диапазон")
    padded_start = max(0.0, start - pad)
    padded_end = end + tail
    if vod_duration is not None:
        padded_end = min(padded_end, max(padded_start + 0.2, vod_duration))
    if padded_end <= padded_start:
        raise ClipError("пустой диапазон")
    spec = f"*{format_ts(padded_start)}-{format_ts(padded_end)}"
    fmt = AUDIO_FORMAT if audio_only else VIDEO_FORMAT
    cmd = [
        *yt_dlp_argv(python, ffmpeg),
        "--no-playlist",
        "--no-warnings",
        *_progress_flags(progress),
        "--force-overwrites",
        "--retries",
        "5",
        "--fragment-retries",
        "5",
        "--socket-timeout",
        "30",
        "--download-sections",
        spec,
        "-f",
        fmt,
        *(["--merge-output-format", "mp4"] if not audio_only else []),
        "-o",
        output_template,
        url,
    ]
    return cmd, padded_start, padded_end


def audio_download_command(
    python: str,
    url: str,
    output_template: str,
    *,
    ffmpeg: str,
    progress: bool = False,
) -> list[str]:
    return [
        *yt_dlp_argv(python, ffmpeg),
        "--no-playlist",
        "--no-warnings",
        *_progress_flags(progress),
        "--force-overwrites",
        "--retries",
        "5",
        "--fragment-retries",
        "5",
        "--socket-timeout",
        "30",
        "-f",
        AUDIO_FORMAT,
        "-o",
        output_template,
        url,
    ]


def metadata_command(python: str, url: str, *, ffmpeg: str) -> list[str]:
    return [
        *yt_dlp_argv(python, ffmpeg),
        "--no-playlist",
        "--no-warnings",
        "--skip-download",
        "--print",
        "%(id)s\x1f%(duration)s\x1f%(uploader_id)s\x1f%(height)s",
        url,
    ]


def resolve_trim(
    *,
    range_start: float,
    range_end: float,
    padded_start: float,
    padded_end: float,
    file_duration: float,
    file_start: float,
) -> tuple[float, float]:
    requested_span = max(0.0, padded_end - padded_start)
    extra = file_duration - requested_span
    lead = file_start if 0 < file_start < 5 else 0.0
    if extra > 0.35:
        lead += extra
    trim = lead + max(0.0, range_start - padded_start)
    duration = range_end - range_start
    if trim < 0:
        trim = 0.0
    available = file_duration - trim
    if available < duration - 0.45:
        raise ClipError("сегмент короче запроса")
    if trim + duration > file_duration:
        duration = max(0.0, file_duration - trim)
    return trim, duration


def parse_metadata(text: str) -> VodMeta:
    line = ""
    for raw in text.splitlines():
        if "\x1f" in raw:
            line = raw.strip()
    if not line:
        raise ClipError("не получил метаданные VOD")
    parts = line.split("\x1f")
    if len(parts) < 4:
        raise ClipError("не получил метаданные VOD")
    raw_id, raw_duration, channel, raw_height = parts[:4]
    video_id = raw_id[1:] if raw_id.startswith("v") and raw_id[1:].isdigit() else raw_id
    try:
        duration = float(raw_duration)
    except ValueError as exc:
        raise ClipError("не получил метаданные VOD") from exc
    height = 0
    if raw_height and raw_height not in {"NA", "None"}:
        try:
            height = int(float(raw_height))
        except ValueError:
            height = 0
    login = (channel or "").strip().lstrip("@")
    if not login or login in {"NA", "None"}:
        login = f"vod{video_id}"
    return VodMeta(video_id=video_id, duration=duration, channel=login.lower(), height=height)


def _stop_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def run_yt_dlp(
    cmd: list[str],
    timeout: float,
    on_progress: Callable[[float], None] | None = None,
    stall_timeout: float = STALL_TIMEOUT,
) -> str:
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []
    activity = time.monotonic()
    started = activity

    def _consume(stream, sink: list[str]) -> None:
        nonlocal activity
        if stream is None:
            return
        try:
            for line in stream:
                activity = time.monotonic()
                sink.append(line)
                if on_progress is None:
                    continue
                percent = parse_ytdlp_percent(line)
                if percent is None:
                    continue
                try:
                    on_progress(percent)
                except Exception:
                    logger.exception("yt-dlp progress")
        except Exception:
            logger.debug("yt-dlp read ended", exc_info=True)

    readers = [
        threading.Thread(target=_consume, args=(process.stdout, stdout_parts), daemon=True),
        threading.Thread(target=_consume, args=(process.stderr, stderr_parts), daemon=True),
    ]
    for reader in readers:
        reader.start()
    timed_out = False
    code = 1
    try:
        while True:
            try:
                code = process.wait(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                now = time.monotonic()
                if now - started > timeout or now - activity > stall_timeout:
                    timed_out = True
                    _stop_process(process)
                    break
    finally:
        if process.poll() is None:
            _stop_process(process)
        for reader in readers:
            reader.join(timeout=2)
    if timed_out:
        raise ClipError("таймаут скачивания")
    stdout = "".join(stdout_parts)
    stderr = "".join(stderr_parts)
    if code != 0:
        detail = yt_dlp_error_line(stderr, stdout)
        logger.warning("yt-dlp failed: %s", stderr[-2000:])
        raise ClipError(detail)
    return stdout


def _progress_flags(enabled: bool) -> list[str]:
    if not enabled:
        return ["--no-progress"]
    return ["--newline", "--progress-template", PROGRESS_TEMPLATE]


def newest_media(directory: Path) -> Path:
    files = [
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in MEDIA_SUFFIXES and not path.name.endswith(".part")
    ]
    if not files:
        raise ClipError("сегмент не скачался")
    return max(files, key=lambda path: path.stat().st_mtime)


def fetch_metadata(url: str, python: str | None = None, *, ffmpeg: str) -> VodMeta:
    cmd = metadata_command(python or sys.executable, url, ffmpeg=ffmpeg)
    output = run_yt_dlp(cmd, timeout=120)
    return parse_metadata(output)


def download_section(
    *,
    url: str,
    start: float,
    end: float,
    directory: Path,
    pad: float,
    tail: float,
    vod_duration: float | None,
    ffmpeg_probe,
    ffmpeg: str,
    audio_only: bool = False,
    python: str | None = None,
    on_progress: Callable[[float], None] | None = None,
) -> SectionDownload:
    directory.mkdir(parents=True, exist_ok=True)
    template = str(directory / ("audio.%(ext)s" if audio_only else "section.%(ext)s"))
    cmd, padded_start, padded_end = section_download_command(
        python or sys.executable,
        url,
        start,
        end,
        template,
        pad,
        tail,
        vod_duration,
        audio_only=audio_only,
        ffmpeg=ffmpeg,
        progress=on_progress is not None,
    )
    run_yt_dlp(
        cmd,
        timeout=section_timeout(end - start),
        on_progress=on_progress,
        stall_timeout=STALL_TIMEOUT,
    )
    path = newest_media(directory)
    if audio_only:
        return SectionDownload(path, padded_start, padded_end, 0.0, end - start)
    info = ffmpeg_probe(path)
    trim, duration = resolve_trim(
        range_start=start,
        range_end=end,
        padded_start=padded_start,
        padded_end=padded_end,
        file_duration=info.duration,
        file_start=info.start_time,
    )
    logger.info(
        "section file=%.3fs requested=%.3fs trim=%.3fs dur=%.3fs",
        info.duration,
        padded_end - padded_start,
        trim,
        duration,
    )
    return SectionDownload(path, padded_start, padded_end, trim, duration)


def download_audio(
    url: str,
    directory: Path,
    python: str | None = None,
    *,
    ffmpeg: str,
    on_progress: Callable[[float], None] | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    cmd = audio_download_command(
        python or sys.executable,
        url,
        str(directory / "full.%(ext)s"),
        ffmpeg=ffmpeg,
        progress=on_progress is not None,
    )
    run_yt_dlp(cmd, timeout=1800, on_progress=on_progress)
    return newest_media(directory)


def yt_dlp_error_line(stderr: str, stdout: str = "") -> str:
    lines = [line.strip() for line in (stderr or "").splitlines() if line.strip()]
    for line in lines:
        lowered = line.lower()
        if "ffmpeg could not be found" in lowered or "ffmpeg not found" in lowered:
            return line[:200]
    errors = [line for line in lines if line.startswith("ERROR:")]
    for line in errors:
        lowered = line.lower()
        if ".part" in lowered and "no such file" in lowered:
            continue
        return line[:200]
    if errors:
        return errors[0][:200]
    return _last_line(stderr) or _last_line(stdout) or "yt-dlp"


def _last_line(text: str) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1][:200] if lines else ""
