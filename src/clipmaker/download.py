from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

import httpx

from clipmaker.errors import ClipError
from clipmaker.ffmpeg_util import kill_group, popen_group, run_ffmpeg
from clipmaker.hls import (
    MasterPlaylist,
    MediaPlaylist,
    SegmentSpan,
    choose_variant,
    parse_playlist,
    select_segments,
)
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


def _stop_process(process) -> None:
    kill_group(process)


def run_yt_dlp(
    cmd: list[str],
    timeout: float,
    on_progress: Callable[[float], None] | None = None,
    stall_timeout: float = STALL_TIMEOUT,
) -> str:
    process = popen_group(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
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


SEGMENT_WORKERS = 8
SEGMENT_ATTEMPTS = 5
_HTTP_TIMEOUT = httpx.Timeout(30.0, connect=10.0)
_HTTP_HEADERS = {"User-Agent": "clip-maker-bot"}


@dataclass(frozen=True)
class _Part:
    url: str
    dest: Path
    byterange: tuple[int, int] | None = None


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
    on_progress: Callable[..., None] | None = None,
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
    try:
        return _download_via_segments(
            url=url,
            start=start,
            end=end,
            padded_start=padded_start,
            padded_end=padded_end,
            directory=directory,
            ffmpeg_probe=ffmpeg_probe,
            ffmpeg=ffmpeg,
            audio_only=audio_only,
            python=python or sys.executable,
            on_progress=on_progress,
        )
    except ClipError as exc:
        if "пустой диапазон" in str(exc):
            raise
        logger.warning("segment download failed (%s), using yt-dlp sections", exc)
    except Exception as exc:
        logger.warning("segment download failed (%s), using yt-dlp sections", exc)
    shutil.rmtree(directory / "parts", ignore_errors=True)
    return _download_via_ytdlp(
        cmd,
        directory=directory,
        start=start,
        end=end,
        padded_start=padded_start,
        padded_end=padded_end,
        ffmpeg_probe=ffmpeg_probe,
        audio_only=audio_only,
        on_progress=on_progress,
    )


def _download_via_ytdlp(
    cmd: list[str],
    *,
    directory: Path,
    start: float,
    end: float,
    padded_start: float,
    padded_end: float,
    ffmpeg_probe,
    audio_only: bool,
    on_progress,
) -> SectionDownload:
    run_yt_dlp(
        cmd,
        timeout=section_timeout(end - start),
        on_progress=on_progress,
        stall_timeout=STALL_TIMEOUT,
    )
    return _finish_section(
        newest_media(directory),
        start=start,
        end=end,
        padded_start=padded_start,
        padded_end=padded_end,
        ffmpeg_probe=ffmpeg_probe,
        audio_only=audio_only,
    )


def _download_via_segments(
    *,
    url: str,
    start: float,
    end: float,
    padded_start: float,
    padded_end: float,
    directory: Path,
    ffmpeg_probe,
    ffmpeg: str,
    audio_only: bool,
    python: str,
    on_progress,
) -> SectionDownload:
    deadline = time.monotonic() + section_timeout(end - start)
    media_urls = resolve_media_urls(
        python,
        url,
        ffmpeg,
        audio_only,
        timeout=max(1.0, deadline - time.monotonic()),
        stall_timeout=STALL_TIMEOUT,
    )
    spans = []
    for index, media_url in enumerate(media_urls):
        want_audio = audio_only or (len(media_urls) > 1 and index > 0)
        spans.append(
            select_segments(
                load_media_playlist(media_url, audio_only=want_audio),
                padded_start,
                padded_end,
            )
        )
    parts_root = directory / "parts"
    shutil.rmtree(parts_root, ignore_errors=True)
    parts_root.mkdir(parents=True)
    folders = []
    jobs: list[_Part] = []
    for index, span in enumerate(spans):
        folder = parts_root / str(index)
        part_jobs, pieces, init_path = _plan_parts(span, folder)
        jobs.extend(part_jobs)
        folders.append((folder, pieces, init_path, span))

    def on_count(done: int, count: int) -> None:
        _emit_progress(on_progress, done, count)

    download_segment_files(jobs, stall_timeout=STALL_TIMEOUT, deadline=deadline, on_count=on_count)
    built: list[Path] = []
    for folder, pieces, init_path, span in folders:
        dest = folder / ("audio.m4a" if audio_only and len(spans) == 1 else "clip.mp4")
        _assemble_span(
            ffmpeg,
            folder,
            pieces,
            init_path,
            offset=max(0.0, padded_start - span.origin),
            length=max(0.05, padded_end - padded_start),
            dest=dest,
            timeout=max(30.0, deadline - time.monotonic()),
        )
        built.append(dest)
    final = directory / ("audio.m4a" if audio_only else "section.mp4")
    if len(built) == 1:
        built[0].replace(final)
    else:
        _mux(ffmpeg, built[0], built[1], final, timeout=max(30.0, deadline - time.monotonic()))
    shutil.rmtree(parts_root, ignore_errors=True)
    logger.info(
        "hls section %s..%s segments=%s origin=%.3f",
        format_ts(padded_start),
        format_ts(padded_end),
        sum(len(span.segments) for span in spans),
        spans[0].origin,
    )
    return _finish_section(
        final,
        start=start,
        end=end,
        padded_start=padded_start,
        padded_end=padded_end,
        ffmpeg_probe=ffmpeg_probe,
        audio_only=audio_only,
    )


def _finish_section(
    path: Path,
    *,
    start: float,
    end: float,
    padded_start: float,
    padded_end: float,
    ffmpeg_probe,
    audio_only: bool,
) -> SectionDownload:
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


def resolve_media_urls(
    python: str,
    url: str,
    ffmpeg: str,
    audio_only: bool,
    timeout: float,
    stall_timeout: float,
) -> list[str]:
    cmd = [
        *yt_dlp_argv(python, ffmpeg),
        "--no-playlist",
        "--no-warnings",
        "-g",
        "-f",
        AUDIO_FORMAT if audio_only else VIDEO_FORMAT,
        url,
    ]
    output = run_yt_dlp(cmd, timeout=timeout, stall_timeout=stall_timeout)
    found = [line.strip() for line in output.splitlines() if line.strip().startswith(("http://", "https://"))]
    if not found:
        raise ClipError("сегмент не скачался")
    return found


def load_media_playlist(url: str, *, audio_only: bool) -> MediaPlaylist:
    parsed = _read_playlist(url)
    hops = 0
    while isinstance(parsed, MasterPlaylist):
        hops += 1
        if hops > 2:
            raise ClipError("сегмент не скачался")
        nxt = parsed.audio_url if audio_only and parsed.audio_url else choose_variant(parsed)
        parsed = _read_playlist(nxt)
    return parsed


def fetch_text(url: str) -> str:
    with httpx.Client(timeout=_HTTP_TIMEOUT, follow_redirects=True, headers=_HTTP_HEADERS) as client:
        response = client.get(url)
        response.raise_for_status()
        text = response.text
    if not text.lstrip("\ufeff").lstrip().startswith("#EXTM3U"):
        raise ClipError("сегмент не скачался")
    return text


def download_segment_files(
    parts: list[_Part],
    *,
    stall_timeout: float,
    deadline: float,
    on_count: Callable[[int, int], None] | None = None,
) -> None:
    if not parts:
        raise ClipError("сегмент не скачался")
    stop = threading.Event()
    lock = threading.Lock()
    last = time.monotonic()
    done = 0
    http = httpx.Client(timeout=_HTTP_TIMEOUT, follow_redirects=True, headers=_HTTP_HEADERS)

    def touch() -> None:
        nonlocal last
        with lock:
            last = time.monotonic()

    def one(part: _Part) -> None:
        nonlocal done
        _fetch_part(http, part, stop, touch, deadline)
        with lock:
            done += 1
            count = done
        if on_count is None:
            return
        try:
            on_count(count, len(parts))
        except Exception:
            logger.exception("segment progress")

    timed_out = False
    workers = min(SEGMENT_WORKERS, len(parts))
    pool = ThreadPoolExecutor(max_workers=workers)
    futures = [pool.submit(one, part) for part in parts]
    try:
        while True:
            if all(item.done() for item in futures):
                break
            for item in futures:
                if not item.done():
                    continue
                error = item.exception()
                if error is not None:
                    stop.set()
                    http.close()
                    raise error
            now = time.monotonic()
            with lock:
                idle = now - last
            if now > deadline or idle > stall_timeout:
                timed_out = True
                stop.set()
                http.close()
                raise ClipError("таймаут скачивания")
            time.sleep(0.2)
        for item in futures:
            item.result()
    finally:
        pool.shutdown(wait=not timed_out, cancel_futures=True)
        http.close()


def _fetch_part(http: httpx.Client, part: _Part, stop: threading.Event, touch: Callable[[], None], deadline: float) -> None:
    headers = {}
    if part.byterange is not None:
        length, offset = part.byterange
        headers["Range"] = f"bytes={offset}-{offset + length - 1}"
    last_error: Exception | None = None
    for attempt in range(SEGMENT_ATTEMPTS):
        if stop.is_set() or time.monotonic() > deadline:
            raise ClipError("таймаут скачивания")
        temporary = part.dest.with_suffix(part.dest.suffix + ".part")
        try:
            with http.stream("GET", part.url, headers=headers) as response:
                response.raise_for_status()
                with temporary.open("wb") as handle:
                    for chunk in response.iter_bytes(64 * 1024):
                        if stop.is_set() or time.monotonic() > deadline:
                            raise ClipError("таймаут скачивания")
                        if not chunk:
                            continue
                        handle.write(chunk)
                        touch()
            temporary.replace(part.dest)
            touch()
            return
        except ClipError:
            temporary.unlink(missing_ok=True)
            raise
        except Exception as exc:
            last_error = exc
            temporary.unlink(missing_ok=True)
            if stop.is_set():
                raise ClipError("таймаут скачивания") from exc
            time.sleep(min(2.0, 0.25 * (attempt + 1)))
    raise ClipError("сегмент не скачался") from last_error


def _read_playlist(url: str) -> MediaPlaylist | MasterPlaylist:
    return parse_playlist(fetch_text(url), url)


def _plan_parts(span: SegmentSpan, folder: Path) -> tuple[list[_Part], list[tuple[Path, float]], Path | None]:
    folder.mkdir(parents=True, exist_ok=True)
    jobs: list[_Part] = []
    init_path = None
    if span.init_url:
        init_path = folder / f"init{_suffix(span.init_url)}"
        jobs.append(_Part(span.init_url, init_path, None))
    pieces: list[tuple[Path, float]] = []
    for index, segment in enumerate(span.segments):
        dest = folder / f"{index:05d}{_suffix(segment.url)}"
        jobs.append(_Part(segment.url, dest, segment.byterange))
        pieces.append((dest, segment.duration))
    return jobs, pieces, init_path


def _assemble_span(
    ffmpeg: str,
    folder: Path,
    pieces: list[tuple[Path, float]],
    init_path: Path | None,
    *,
    offset: float,
    length: float,
    dest: Path,
    timeout: float,
) -> None:
    playlist = folder / "slice.m3u8"
    lines = [
        "#EXTM3U",
        "#EXT-X-VERSION:7",
        "#EXT-X-TARGETDURATION:20",
        "#EXT-X-PLAYLIST-TYPE:VOD",
    ]
    if init_path is not None:
        lines.append(f'#EXT-X-MAP:URI="{init_path.name}"')
    for path, duration in pieces:
        lines.append(f"#EXTINF:{duration:.3f},")
        lines.append(path.name)
    lines.append("#EXT-X-ENDLIST")
    playlist.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-protocol_whitelist",
        "file,crypto,data",
        "-ss",
        f"{max(0.0, offset):.3f}",
        "-i",
        str(playlist),
        "-t",
        f"{length:.3f}",
        "-c",
        "copy",
        "-avoid_negative_ts",
        "make_zero",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    run_ffmpeg(cmd, timeout=timeout)


def _mux(ffmpeg: str, video: Path, audio: Path, dest: Path, *, timeout: float) -> None:
    run_ffmpeg(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video),
            "-i",
            str(audio),
            "-c",
            "copy",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-shortest",
            "-movflags",
            "+faststart",
            str(dest),
        ],
        timeout=timeout,
    )


def _emit_progress(on_progress, done: int, total: int) -> None:
    if on_progress is None or total <= 0:
        return
    percent = 100.0 * done / total
    detail = f"{done}/{total}"
    try:
        on_progress(percent, detail)
    except TypeError:
        on_progress(percent)


def _suffix(url: str) -> str:
    suffix = Path(unquote(urlparse(url).path)).suffix.lower()
    if suffix in {".ts", ".m4s", ".mp4", ".m4a", ".aac", ".mp3"}:
        return suffix
    return ".ts"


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
