from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from clipmaker.edit import END_CARD_SECONDS, FLASH_SECONDS, HOOK_SECONDS, XFADE
from clipmaker.errors import ClipError

OUT_W = 1080
OUT_H = 1920
CAM_H = 720
GAME_H = 1200


@dataclass(frozen=True)
class Crop:
    x: int
    y: int
    w: int
    h: int
    ref_width: int = 1920
    ref_height: int = 1080
    no_webcam: bool = False

    def key(self) -> str:
        if self.no_webcam:
            return "nocam"
        return f"{self.x},{self.y} {self.w}x{self.h}"


@dataclass(frozen=True)
class OverlaySpec:
    margin: int
    asset_duration: float
    crop_x: int | None = None
    crop_y: int | None = None
    crop_w: int | None = None
    crop_h: int | None = None
    max_width: int = 980


def fit_crop(crop: Crop, src_w: int, src_h: int) -> tuple[int, int, int, int]:
    if crop.ref_width <= 0 or crop.ref_height <= 0:
        raise ClipError("кроп вне кадра")
    sx = src_w / crop.ref_width
    sy = src_h / crop.ref_height
    x = int(round(crop.x * sx))
    y = int(round(crop.y * sy))
    w = int(round(crop.w * sx))
    h = int(round(crop.h * sy))
    x -= x % 2
    y -= y % 2
    w -= w % 2
    h -= h % 2
    x = max(0, x)
    y = max(0, y)
    if x >= src_w or y >= src_h:
        raise ClipError("кроп вне кадра")
    w = min(w, src_w - x)
    h = min(h, src_h - y)
    w -= w % 2
    h -= h % 2
    if w < 2 or h < 2:
        raise ClipError("кроп вне кадра")
    return x, y, w, h


def cover_filter(src_w: int, src_h: int, out_w: int, out_h: int) -> str:
    if src_h <= 0 or src_w <= 0:
        raise ClipError("пустое видео")
    if src_w / src_h >= out_w / out_h:
        return (
            f"scale=-2:{out_h}:flags=lanczos,crop={out_w}:{out_h}:(iw-{out_w})/2:0,"
            "setsar=1,format=yuv420p"
        )
    return (
        f"scale={out_w}:-2:flags=lanczos,crop={out_w}:{out_h}:0:(ih-{out_h})/2,"
        "setsar=1,format=yuv420p"
    )


def escape_filter_path(path: str) -> str:
    return (
        path.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", r"\'")
        .replace(",", r"\,")
        .replace(";", r"\;")
        .replace("[", r"\[")
        .replace("]", r"\]")
    )


def overlay_timing(clip_duration: float, asset_duration: float) -> tuple[float, float, float]:
    shown = min(max(clip_duration, 0.0), max(asset_duration, 0.0))
    head = max(0.0, asset_duration - clip_duration)
    delay = max(0.0, clip_duration - shown)
    return head, shown, delay


def end_overlay_timing(
    clip_duration: float,
    asset_duration: float,
    window: float = END_CARD_SECONDS,
) -> tuple[float, float, float]:
    shown = min(max(clip_duration, 0.0), max(asset_duration, 0.0), max(window, 0.0))
    delay = max(0.0, clip_duration - shown)
    return 0.0, shown, delay


def encode_args(crf: int, preset: str) -> list[str]:
    return [
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-preset",
        preset,
        "-pix_fmt",
        "yuv420p",
        "-r",
        "60",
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
    ]


def _trim(start: float, end: float) -> str:
    return f"trim=start={start:.3f}:end={end:.3f},setpts=PTS-STARTPTS,fps=60"


def _audio(start: float, end: float, has_audio: bool, duration: float) -> str:
    if has_audio:
        return f"[0:a]atrim=start={start:.3f}:end={end:.3f},asetpts=PTS-STARTPTS[aout]"
    return (
        "anullsrc=sample_rate=48000:channel_layout=stereo,"
        f"atrim=duration={duration:.3f},asetpts=PTS-STARTPTS[aout]"
    )


def _ass_filter(ass_path: str | None, fonts_dir: str | None) -> str:
    if not ass_path:
        return ""
    escaped = escape_filter_path(ass_path)
    if fonts_dir:
        return f"ass={escaped}:fontsdir={escape_filter_path(fonts_dir)}"
    return f"ass={escaped}"


def _overlay_filter(
    spec: OverlaySpec,
    clip_duration: float,
    *,
    input_index: int = 1,
    source: str = "[vsub]",
    window: float | None = None,
) -> str:
    if window is None:
        head, shown, delay = overlay_timing(clip_duration, spec.asset_duration)
    else:
        head, shown, delay = end_overlay_timing(clip_duration, spec.asset_duration, window)
    parts: list[str] = []
    if None not in (spec.crop_x, spec.crop_y, spec.crop_w, spec.crop_h):
        parts.append(f"crop={spec.crop_w}:{spec.crop_h}:{spec.crop_x}:{spec.crop_y}")
    if spec.crop_w and spec.crop_w > spec.max_width:
        parts.append(f"scale={spec.max_width}:-2:flags=lanczos")
    elif spec.crop_w is None:
        parts.append("scale=-2:520:flags=lanczos")
    parts.append(f"trim=start={head:.3f}:duration={shown:.3f}")
    parts.append(f"setpts=PTS-STARTPTS+{delay:.3f}/TB")
    parts.append("chromakey=0x00FF00:0.12:0.08")
    parts.append("despill=type=green:mix=0.4")
    parts.append("format=yuva420p")
    chain = ",".join(parts)
    return (
        f"[{input_index}:v]{chain}[ov];"
        f"{source}[ov]overlay=x=(W-w)/2:y=H-h-{spec.margin}:eof_action=pass:repeatlast=0:format=auto[vout]"
    )


def build_graph(
    *,
    src_w: int,
    src_h: int,
    crop: Crop | None,
    trim_start: float,
    duration: float,
    ass_path: str | None,
    fonts_dir: str | None,
    overlay: OverlaySpec | None,
    has_audio: bool,
) -> str:
    if duration <= 0:
        raise ClipError("пустой диапазон")
    end = trim_start + duration
    video_trim = _trim(trim_start, end)
    if crop is None or crop.no_webcam:
        base = f"[0:v]{video_trim},{cover_filter(src_w, src_h, OUT_W, OUT_H)}[vbase]"
    else:
        x, y, w, h = fit_crop(crop, src_w, src_h)
        cam = f"crop={w}:{h}:{x}:{y},scale={OUT_W}:{CAM_H}:flags=lanczos,setsar=1,format=yuv420p"
        game = cover_filter(src_w, src_h, OUT_W, GAME_H)
        base = (
            f"[0:v]{video_trim},split=2[vcam][vgame];"
            f"[vcam]{cam}[cam];"
            f"[vgame]{game}[game];"
            f"[cam][game]vstack=inputs=2[vbase]"
        )
    ass = _ass_filter(ass_path, fonts_dir)
    if ass:
        styled = f"[vbase]{ass}[vsub]"
    else:
        styled = "[vbase]null[vsub]"
    if overlay is not None:
        tail = _overlay_filter(overlay, duration)
    else:
        tail = "[vsub]null[vout]"
    audio = _audio(trim_start, end, has_audio, duration)
    return ";".join((base, styled, tail, audio))


def render_command(
    ffmpeg: str,
    source: str,
    output: str,
    graph: str,
    crf: int,
    preset: str,
    duration: float,
    overlay_path: str | None = None,
) -> list[str]:
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", source]
    if overlay_path:
        cmd.extend(["-i", overlay_path])
    cmd.extend(
        [
            "-filter_complex",
            graph,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            *encode_args(crf, preset),
            "-t",
            f"{duration:.3f}",
            "-progress",
            "pipe:1",
            "-nostats",
            output,
        ]
    )
    return cmd


def zoom_filter(zoom: float, face: bool) -> str:
    if zoom < 1.02:
        return "setsar=1,format=yuv420p"
    sw = int(round(OUT_W * zoom))
    sh = int(round(OUT_H * zoom))
    if sw % 2:
        sw += 1
    if sh % 2:
        sh += 1
    x = max(0, (sw - OUT_W) // 2)
    y = 0 if face else max(0, (sh - OUT_H) // 2)
    return f"scale={sw}:{sh}:flags=lanczos,crop={OUT_W}:{OUT_H}:{x}:{y},setsar=1,format=yuv420p"


def _segment_row(
    row: Sequence[object],
) -> tuple[str, float, float, float, bool, bool, float]:
    kind, start, end, zoom, face, fade_in = row[:6]
    fade = float(row[6]) if len(row) > 6 else XFADE
    return str(kind), float(start), float(end), float(zoom), bool(face), bool(fade_in), fade


def _audio_fade(duration: float, fade_in: bool, fade_in_s: float, fade_out_s: float) -> str:
    parts: list[str] = []
    fade_in_s = min(max(0.0, fade_in_s), max(0.0, duration) / 3)
    fade_out_s = min(max(0.0, fade_out_s), max(0.0, duration) / 3)
    if fade_in and fade_in_s >= 0.001:
        parts.append(f"afade=t=in:st=0:d={fade_in_s:.3f}:curve=qsin")
    if fade_out_s >= 0.001:
        parts.append(f"afade=t=out:st={max(0.0, duration - fade_out_s):.3f}:d={fade_out_s:.3f}:curve=qsin")
    if not parts:
        return ""
    return "," + ",".join(parts)


def _stereo() -> str:
    return "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"


def _video_piece(
    index: int,
    kind: str,
    start: float,
    end: float,
    zoom: float,
    face: bool,
    crop: Crop | None,
    src_w: int,
    src_h: int,
) -> str:
    label = f"v{index}"
    if kind == "flash":
        return (
            f"color=c=white:s={OUT_W}x{OUT_H}:r=60,"
            f"trim=duration={FLASH_SECONDS:.6f},setpts=PTS-STARTPTS,fps=60,format=yuv420p[{label}]"
        )
    if end - start < 0.02:
        raise ClipError("пустой кусок")
    trim = f"trim=start={start:.3f}:end={end:.3f},setpts=PTS-STARTPTS,fps=60"
    zoomed = zoom_filter(zoom, face)
    if crop is None:
        return f"[0:v]{trim},{cover_filter(src_w, src_h, OUT_W, OUT_H)},{zoomed}[{label}]"
    x, y, w, h = fit_crop(crop, src_w, src_h)
    cam = (
        f"crop={w}:{h}:{x}:{y},"
        f"scale={OUT_W}:{CAM_H}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={OUT_W}:{CAM_H},setsar=1,format=yuv420p"
    )
    game = cover_filter(src_w, src_h, OUT_W, GAME_H)
    return (
        f"[0:v]{trim},split=2[g{index}][c{index}];"
        f"[c{index}]{cam}[co{index}];"
        f"[g{index}]{game}[go{index}];"
        f"[co{index}][go{index}]vstack=inputs=2,setsar=1,fps=60,format=yuv420p,{zoomed}[{label}]"
    )


def _audio_piece(
    index: int,
    kind: str,
    start: float,
    end: float,
    fade_in: bool,
    has_audio: bool,
    fade_in_s: float = XFADE,
    fade_out_s: float = XFADE,
) -> str:
    label = f"a{index}"
    if kind == "flash":
        return (
            "aevalsrc=0.25*sin(2*PI*(1400-800*t)*t):"
            f"d={FLASH_SECONDS + 0.05:.3f}:s=48000,"
            f"atrim=duration={FLASH_SECONDS:.6f},asetpts=PTS-STARTPTS,volume=0.35,{_stereo()}[{label}]"
        )
    duration = max(0.04, end - start)
    fades = _audio_fade(duration, fade_in, fade_in_s, fade_out_s)
    if has_audio:
        return (
            f"[0:a]atrim=start={start:.3f}:end={end:.3f},asetpts=PTS-STARTPTS"
            f"{fades},{_stereo()}[{label}]"
        )
    return (
        "anullsrc=sample_rate=48000:channel_layout=stereo,"
        f"atrim=duration={duration:.3f},asetpts=PTS-STARTPTS,{_stereo()}[{label}]"
    )


def build_template_graph(
    *,
    src_w: int,
    src_h: int,
    crop: Crop | None,
    segments: Sequence[Sequence[object]],
    ass_path: str | None,
    fonts_dir: str | None,
    title: bool,
    overlay: OverlaySpec | None,
    has_audio: bool,
    duration: float,
) -> str:
    if not segments:
        raise ClipError("пустой диапазон")
    parts: list[str] = []
    vlabels: list[str] = []
    alabels: list[str] = []
    rows = [_segment_row(row) for row in segments]
    for index, (kind, start, end, zoom, face, fade_in, fade) in enumerate(rows):
        fade_out = rows[index + 1][6] if index + 1 < len(rows) else XFADE
        parts.append(_video_piece(index, kind, start, end, zoom, face, crop, src_w, src_h))
        parts.append(_audio_piece(index, kind, start, end, fade_in, has_audio, fade, fade_out))
        vlabels.append(f"[v{index}]")
        alabels.append(f"[a{index}]")
    count = len(segments)
    parts.append("".join(vlabels) + f"concat=n={count}:v=1:a=0[vcat]")
    parts.append("".join(alabels) + f"concat=n={count}:v=0:a=1[acat]")
    ass = _ass_filter(ass_path, fonts_dir)
    if ass:
        parts.append(f"[vcat]{ass}[vsub]")
    else:
        parts.append("[vcat]null[vsub]")
    video = "[vsub]"
    next_input = 1
    if title:
        parts.append(f"[{next_input}:v]format=rgba[hookpng]")
        parts.append(
            f"{video}[hookpng]overlay=0:0:enable='lt(t,{HOOK_SECONDS:.3f})':format=auto[vhook]"
        )
        video = "[vhook]"
        next_input += 1
    if overlay is not None:
        parts.append(
            _overlay_filter(
                overlay,
                duration,
                input_index=next_input,
                source=video,
                window=END_CARD_SECONDS,
            )
        )
    else:
        parts.append(f"{video}format=yuv420p,setsar=1[vout]")
    parts.append(f"[acat]highpass=f=80,{_stereo()}[aout]")
    return ";".join(parts)


def build_audio_edit_graph(
    segments: Sequence[Sequence[object]],
    has_audio: bool,
) -> str:
    parts: list[str] = []
    labels: list[str] = []
    rows = [_segment_row(row) for row in segments]
    for index, (kind, start, end, _zoom, _face, fade_in, fade) in enumerate(rows):
        fade_out = rows[index + 1][6] if index + 1 < len(rows) else XFADE
        parts.append(_audio_piece(index, kind, start, end, fade_in, has_audio, fade, fade_out))
        labels.append(f"[a{index}]")
    count = len(segments)
    parts.append("".join(labels) + f"concat=n={count}:v=0:a=1[acat]")
    parts.append("[acat]highpass=f=80,aformat=sample_fmts=fltp:sample_rates=16000:channel_layouts=mono[aout]")
    return ";".join(parts)


def render_template_command(
    ffmpeg: str,
    source: str,
    output: str,
    graph: str,
    crf: int,
    preset: str,
    duration: float,
    title_png: str | None = None,
    overlay_path: str | None = None,
) -> list[str]:
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", source]
    if title_png:
        cmd.extend(["-loop", "1", "-framerate", "60", "-i", title_png])
    if overlay_path:
        cmd.extend(["-i", overlay_path])
    cmd.extend(
        [
            "-filter_complex",
            graph,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            *encode_args(crf, preset),
            "-t",
            f"{duration:.3f}",
            "-progress",
            "pipe:1",
            "-nostats",
            output,
        ]
    )
    return cmd
