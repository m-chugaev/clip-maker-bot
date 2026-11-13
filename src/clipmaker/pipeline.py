from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from clipmaker.config import Settings
from clipmaker.download import download_section
from clipmaker.edit import (
    EditPlan,
    Segment,
    drop_silent,
    energy_track,
    levels_for,
    loudnorm_filter,
    map_words,
    merge_words,
    output_boundaries,
    parse_loudnorm,
    plan_edit,
    shift_segments,
    skipped_spans,
    snap_words,
    with_title,
)
from clipmaker.errors import ClipError
from clipmaker.ffmpeg_util import extract_frame, extract_pcm, probe_media, run_ffmpeg
from clipmaker.graph import (
    Crop,
    OverlaySpec,
    build_audio_edit_graph,
    build_template_graph,
    render_template_command,
)
from clipmaker.overlay import detect_content_crop
from clipmaker.subs import Word, build_caption_ass
from clipmaker.titlecard import render_title_png
from clipmaker.titles import llm_hook_title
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


@dataclass
class PreparedClip:
    source: Path
    src_w: int
    src_h: int
    has_audio: bool
    trim_start: float
    duration: float
    words: list[Word]
    plan: EditPlan


def bangers_path(settings: Settings) -> Path:
    return settings.font_path.parent / "Bangers-Regular.ttf"


def _require_fonts(settings: Settings) -> None:
    if not bangers_path(settings).is_file():
        raise ClipError("Нет шрифта Bangers 🔤")
    if not settings.font_path.is_file():
        raise ClipError("Нет шрифта Anton 🔤")


def _filter_rows(segments: list[Segment]) -> list[tuple[str, float, float, float, bool, bool, float]]:
    return [
        (
            segment.kind,
            segment.start,
            segment.end,
            segment.zoom,
            segment.face,
            segment.fade_in,
            segment.fade,
        )
        for segment in segments
    ]


def _listen(
    ffmpeg: str,
    source: Path,
    start: float,
    duration: float,
    settings: Settings,
) -> tuple[list[Word], list[tuple[float, float]], np.ndarray]:
    raw, _seconds = extract_pcm(ffmpeg, source, start, duration)
    pcm = pcm_from_s16le(raw)
    return transcribe_pcm(pcm, settings), energy_track(pcm), pcm


def _retimed_words(
    ffmpeg: str,
    source: Path,
    segments: list[Segment],
    has_audio: bool,
    settings: Settings,
    fallback: list[Word],
    piece_segments: list[Segment],
) -> list[Word]:
    if not has_audio:
        return map_words(fallback, piece_segments)
    graph = build_audio_edit_graph(_filter_rows(segments), True)
    wav = source.parent / "edit.wav"
    if source.parent.name == "src":
        wav = source.parent.parent / "edit.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    duration = sum(segment.duration for segment in segments)
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-filter_complex",
        graph,
        "-map",
        "[aout]",
        str(wav),
    ]
    run_ffmpeg(cmd, timeout=max(180.0, duration * 20))
    raw, _seconds = extract_pcm(ffmpeg, wav, 0, duration + 0.1)
    pcm = pcm_from_s16le(raw)
    try:
        words = transcribe_pcm(pcm, settings)
    except ClipError:
        words = []
    for start, end in skipped_spans(words, duration)[:8]:
        try:
            extra = transcribe_pcm(
                pcm_from_s16le(extract_pcm(ffmpeg, wav, start, end - start)[0]),
                settings,
                vad=False,
            )
        except ClipError:
            continue
        words = merge_words(words, [Word(start + word.start, start + word.end, word.word) for word in extra])
    if not words:
        return map_words(fallback, piece_segments)
    words = drop_silent(words, levels_for(pcm, words))
    return snap_words(words, output_boundaries(segments))


def apply_loudnorm(ffmpeg: str, path: Path) -> None:
    measure = [
        ffmpeg,
        "-hide_banner",
        "-i",
        str(path),
        "-af",
        "loudnorm=I=-14:TP=-1:LRA=11:print_format=json",
        "-f",
        "null",
        "-",
    ]
    try:
        stderr = run_ffmpeg(measure, timeout=180)
    except ClipError:
        stderr = ""
    dest = path.with_name(f"{path.stem}-loud{path.suffix}")
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-af",
        loudnorm_filter(parse_loudnorm(stderr or "")),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    run_ffmpeg(cmd, timeout=180)
    dest.replace(path)


QA_FRAME_FILES = ("qa-hook.jpg", "qa-middle.jpg", "qa-end.jpg")


def write_qa_frames(ffmpeg: str, video: Path, duration: float, work: Path) -> tuple[Path, Path, Path]:
    points = (
        ("hook", min(1.6, max(0.1, duration * 0.2))),
        ("middle", max(0.1, duration / 2)),
        ("end", max(0.1, duration - 0.35)),
    )
    paths: list[Path] = []
    for name, at in points:
        dest = work / f"qa-{name}.jpg"
        extract_frame(ffmpeg, video, dest, at)
        if not dest.is_file() or dest.stat().st_size < 1000:
            logger.warning("qa frame %s missing or too small", dest.name)
            raise ClipError("Не снял проверочный кадр 🖼")
        paths.append(dest)
    return paths[0], paths[1], paths[2]


def inspect_qa_frames(work: Path) -> list[Path]:
    ready: list[Path] = []
    problems: list[str] = []
    for name in QA_FRAME_FILES:
        frame = work / name
        if frame.is_file() and frame.stat().st_size >= 1000:
            ready.append(frame)
        else:
            problems.append(name)
    if problems:
        logger.warning("qa frames problem: %s", ", ".join(problems))
    elif ready:
        logger.info("qa frames ok")
    return ready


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
    plan: EditPlan | None = None,
    retime: bool | None = None,
    on_stage: Callable[[str, float | None], None] | None = None,
) -> Path:
    if duration <= 0:
        raise ClipError("пустой диапазон")
    work.mkdir(parents=True, exist_ok=True)
    _require_fonts(settings)
    source_words = words
    energy: list[tuple[float, float]] | None = None
    pcm = None
    if source_words is None and plan is None:
        if not has_audio:
            source_words = []
            energy = []
        else:
            _stage(on_stage, "speech", None)
            source_words, energy, pcm = _listen(ffmpeg, source, trim_start, duration, settings)
    if plan is None:
        plan = with_title(
            plan_edit(source_words or [], duration, energy=energy, pcm=pcm),
            llm_hook_title(source_words or [], settings, channel=title or ""),
        )
    if retime is None:
        retime = words is None
    piece_segments = list(plan.segments)
    file_segments = shift_segments(piece_segments, trim_start)
    if retime:
        _stage(on_stage, "speech", None)
        spoken = _retimed_words(
            ffmpeg,
            source,
            file_segments,
            has_audio,
            settings,
            source_words or [],
            piece_segments,
        )
    else:
        spoken = map_words(source_words or [], piece_segments)
    output_duration = plan.duration
    ass_path: Path | None = None
    fonts_dir: str | None = None
    if spoken:
        ass_path = work / "subs.ass"
        ass_path.write_text(build_caption_ass(spoken, plan.title or title, output_duration), encoding="utf-8")
        fonts_dir = str(settings.font_path.parent)
    title_png = work / "hook.tiff"
    render_title_png(plan.title, title_png, bangers_path(settings))
    overlay_spec = None
    overlay_file = None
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
        overlay_file = str(settings.overlay_path)
    active_crop = None if crop is None or crop.no_webcam else crop
    graph = build_template_graph(
        src_w=src_w,
        src_h=src_h,
        crop=active_crop,
        segments=_filter_rows(file_segments),
        ass_path=str(ass_path) if ass_path else None,
        fonts_dir=fonts_dir,
        title=True,
        overlay=overlay_spec,
        has_audio=has_audio,
        duration=output_duration,
    )
    output = work / "clip.mp4"
    cmd = render_template_command(
        ffmpeg,
        str(source),
        str(output),
        graph,
        settings.video_crf,
        settings.video_preset,
        output_duration,
        str(title_png),
        overlay_file,
    )
    logger.info(
        "render %s %.3f+%.3f out=%.3f crf=%s preset=%s",
        title,
        trim_start,
        duration,
        output_duration,
        settings.video_crf,
        settings.video_preset,
    )
    _stage(on_stage, "render", 0)
    run_ffmpeg(
        cmd,
        timeout=max(900.0, output_duration * 90),
        on_progress=(lambda percent: _stage(on_stage, "render", percent)) if on_stage else None,
        duration=output_duration,
    )
    if not output.is_file():
        raise ClipError("рендер не создал файл")
    fitted = ensure_size(
        ffmpeg,
        output,
        settings.telegram_max_bytes,
        output_duration,
        on_progress=(lambda percent: _stage(on_stage, "render", percent)) if on_stage else None,
    )
    apply_loudnorm(ffmpeg, fitted)
    write_qa_frames(ffmpeg, fitted, output_duration, work)
    return fitted


def prepare_clip(
    spec: ClipSpec,
    settings: Settings,
    work: Path,
    ffmpeg: str,
    on_stage: Callable[[str, float | None], None] | None = None,
) -> PreparedClip:
    duration = spec.end - spec.start
    if duration > settings.max_clip_seconds:
        raise ClipError(f"фрагмент длиннее {int(settings.max_clip_seconds)} с")
    if duration < 0.4:
        raise ClipError("слишком короткий фрагмент")
    if spec.vod_duration and spec.end > spec.vod_duration + 1:
        raise ClipError("диапазон за концом VOD")
    _require_fonts(settings)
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
    energy: list[tuple[float, float]] = []
    pcm = None
    if info.has_audio:
        _stage(on_stage, "speech", None)
        words, energy, pcm = _listen(ffmpeg, section.path, section.trim_start, section.duration, settings)
    else:
        words = []
    plan = with_title(
        plan_edit(words, section.duration, energy=energy, pcm=pcm),
        llm_hook_title(words, settings, channel=spec.channel),
    )
    return PreparedClip(
        source=section.path,
        src_w=info.width,
        src_h=info.height,
        has_audio=info.has_audio,
        trim_start=section.trim_start,
        duration=section.duration,
        words=words,
        plan=plan,
    )


def run_clip(
    spec: ClipSpec,
    settings: Settings,
    work: Path,
    ffmpeg: str,
    on_stage: Callable[[str, float | None], None] | None = None,
) -> Path:
    prepared = prepare_clip(spec, settings, work, ffmpeg, on_stage)
    return render_source(
        ffmpeg=ffmpeg,
        source=prepared.source,
        src_w=prepared.src_w,
        src_h=prepared.src_h,
        has_audio=prepared.has_audio,
        trim_start=prepared.trim_start,
        duration=prepared.duration,
        crop=None if spec.no_webcam else spec.crop,
        overlay=spec.overlay,
        settings=settings,
        work=work,
        title=spec.channel,
        words=prepared.words,
        plan=prepared.plan,
        retime=True,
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
