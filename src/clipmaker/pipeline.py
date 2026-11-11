from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from clipmaker.config import Settings
from clipmaker.download import download_section
from clipmaker.errors import ClipError
from clipmaker.ffmpeg_util import extract_pcm, probe_media, run_ffmpeg
from clipmaker.graph import Crop, OverlaySpec, build_graph, render_command
from clipmaker.overlay import detect_content_crop
from clipmaker.subs import Word, build_caption_ass
from clipmaker.transcribe import pcm_from_s16le, transcribe_pcm

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClipSpec:
    url: str
    vod_id: str
    channel: str
    start: float
    end: float
    overlay: bool
    no_webcam: bool
    crop: Crop | None
    vod_duration: float


def video_bitrate_for_limit(
    limit_bytes: int,
    duration: float,
    audio_bps: int = 96_000,
    safety: float = 0.90,
) -> int:
    budget = int(limit_bytes * 8 * safety)
    rate = int(budget / max(duration, 0.1)) - audio_bps
    return max(200_000, rate)


def ensure_size(
    ffmpeg: str,
    path: Path,
    limit: int,
    duration: float,
    on_progress: Callable[[float], None] | None = None,
) -> Path:
    if path.stat().st_size <= limit:
        return path
    current = path
    for attempt in range(3):
        rate = int(video_bitrate_for_limit(limit, duration) * (0.8**attempt))
        rate = max(150_000, rate)
        dest = path.with_name(f"fit-{attempt}.mp4")
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(current),
            "-c:v",
            "libx264",
            "-b:v",
            str(rate),
            "-maxrate",
            str(rate),
            "-bufsize",
            str(rate * 2),
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-r",
            "60",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-progress",
            "pipe:1",
            "-nostats",
            str(dest),
        ]
        run_ffmpeg(cmd, timeout=max(600, duration * 40), on_progress=on_progress, duration=duration)
        if dest.stat().st_size <= limit:
            return dest
        current = dest
    if current.stat().st_size <= limit:
        return current
    raise ClipError("файл больше лимита Telegram")


def render_source(
    *,
    ffmpeg: str,
    source: Path,
    src_w: int,
    src_h: int,
    has_audio: bool,
    trim_start: float,
    duration: float,
    crop: Crop | None,
    overlay: bool,
    settings: Settings,
    work: Path,
    title: str,
    words: list[Word] | None = None,
    on_stage: Callable[[str, float | None], None] | None = None,
) -> Path:
    if duration <= 0:
        raise ClipError("пустой диапазон")
    work.mkdir(parents=True, exist_ok=True)
    if words is None:
        if not has_audio:
            words = []
        else:
            _stage(on_stage, "speech", None)
            raw, _seconds = extract_pcm(ffmpeg, source, trim_start, duration)
            words = transcribe_pcm(pcm_from_s16le(raw), settings)
    ass_path: Path | None = None
    fonts_dir: str | None = None
    if words:
        if not settings.font_path.is_file():
            raise ClipError("нет шрифта Anton")
        ass_path = work / "subs.ass"
        ass_path.write_text(build_caption_ass(words, title, duration), encoding="utf-8")
        fonts_dir = str(settings.font_path.parent)
    overlay_spec = None
    overlay_path = None
    if overlay:
        if not settings.overlay_path.is_file():
            raise ClipError("нет файла оверлея")
        asset = probe_media(ffmpeg, settings.overlay_path)
        content = detect_content_crop(ffmpeg, settings.overlay_path, settings.data_dir)
        overlay_spec = OverlaySpec(
            margin=settings.overlay_margin,
            asset_duration=asset.duration,
            crop_x=None if content is None else content.x,
            crop_y=None if content is None else content.y,
            crop_w=None if content is None else content.w,
            crop_h=None if content is None else content.h,
        )
        overlay_path = str(settings.overlay_path)
    active_crop = None if crop is None or crop.no_webcam else crop
    graph = build_graph(
        src_w=src_w,
        src_h=src_h,
        crop=active_crop,
        trim_start=trim_start,
        duration=duration,
        ass_path=str(ass_path) if ass_path else None,
        fonts_dir=fonts_dir,
        overlay=overlay_spec,
        has_audio=has_audio,
    )
    output = work / "clip.mp4"
    cmd = render_command(
        ffmpeg,
        str(source),
        str(output),
        graph,
        settings.video_crf,
        settings.video_preset,
        duration,
        overlay_path,
    )
    logger.info("render %s %.3f+%.3f crf=%s preset=%s", title, trim_start, duration, settings.video_crf, settings.video_preset)
    _stage(on_stage, "render", 0)
    run_ffmpeg(
        cmd,
        timeout=max(900.0, duration * 90),
        on_progress=(lambda percent: _stage(on_stage, "render", percent)) if on_stage else None,
        duration=duration,
    )
    if not output.is_file():
        raise ClipError("рендер не создал файл")
    return ensure_size(
        ffmpeg,
        output,
        settings.telegram_max_bytes,
        duration,
        on_progress=(lambda percent: _stage(on_stage, "render", percent)) if on_stage else None,
    )


def run_clip(
    spec: ClipSpec,
    settings: Settings,
    work: Path,
    ffmpeg: str,
    on_stage: Callable[[str, float | None], None] | None = None,
) -> Path:
    duration = spec.end - spec.start
    if duration > settings.max_clip_seconds:
        raise ClipError(f"фрагмент длиннее {int(settings.max_clip_seconds)} с")
    if duration < 0.4:
        raise ClipError("слишком короткий фрагмент")
    if spec.vod_duration and spec.end > spec.vod_duration + 1:
        raise ClipError("диапазон за концом VOD")
    _stage(on_stage, "download", None)
    section = download_section(
        url=spec.url,
        start=spec.start,
        end=spec.end,
        directory=work / "src",
        pad=settings.section_pad_seconds,
        tail=settings.section_tail_seconds,
        vod_duration=spec.vod_duration or None,
        ffmpeg_probe=lambda path: probe_media(ffmpeg, path),
        ffmpeg=ffmpeg,
        on_progress=(
            (lambda percent, detail=None: _stage(on_stage, "download", percent, detail)) if on_stage else None
        ),
    )
    _stage(on_stage, "download", 100)
    info = probe_media(ffmpeg, section.path)
    return render_source(
        ffmpeg=ffmpeg,
        source=section.path,
        src_w=info.width,
        src_h=info.height,
        has_audio=info.has_audio,
        trim_start=section.trim_start,
        duration=section.duration,
        crop=None if spec.no_webcam else spec.crop,
        overlay=spec.overlay,
        settings=settings,
        work=work,
        title=spec.channel,
        on_stage=on_stage,
    )


def _stage(
    on_stage: Callable[..., None] | None,
    name: str,
    percent: float | None,
    detail: str | None = None,
) -> None:
    if on_stage is not None:
        on_stage(name, percent, detail)
