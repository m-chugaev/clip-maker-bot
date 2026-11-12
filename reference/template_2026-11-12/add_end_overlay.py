#!/usr/bin/env python3
"""Overlay a (possibly green-screen) video on the last N seconds of a vertical clip.

Usage:
  add_end_overlay.py INPUT OUTPUT
  add_end_overlay.py INPUT OVERLAY OUTPUT
  add_end_overlay.py INPUT OUTPUT --overlay OVERLAY --seconds 10 --position bottom

If OVERLAY is omitted, uses /workspace/tools/overlays/subscribe_default.mp4.

The overlay is chroma-keyed when it has a green background and no alpha channel.
Alpha sources (ProRes 4444, WebM/VP9 with alpha, yuva/rgba) are used as-is.
The opaque bounding box is auto-cropped, then the graphic is scaled and placed
at the bottom of the frame (default), above the YouTube Shorts UI.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

TOOLS_DIR = Path(__file__).resolve().parent
DEFAULT_OVERLAY = TOOLS_DIR / "overlays" / "subscribe_default.mp4"

ALPHA_PIXFMT_MARKERS = (
    "yuva",
    "rgba",
    "argb",
    "abgr",
    "bgra",
    "gbrap",
    "gbrapf",
    "ya8",
    "ya16",
    "ayuv",
    "yuva444",
    "yuva422",
    "yuva420",
)

# Tuned on the default subscribe graphic (green ~#0BFE06, white rounded card).
KEY_SIMILARITY = 0.14
KEY_BLEND = 0.10
DESPILL_MIX = 0.5
BBOX_PAD = 12
WIDTH_FRAC = 0.88  # 85–90% of frame width
HEIGHT_CAP_REF = 500  # px, on a 1920-tall frame
MAX_UPSCALE = 1.5
BOTTOM_MARGIN_REF = 260  # px, on a 1920-tall frame
REF_H = 1920
ALPHA_BBOX_THRESHOLD = 16  # treat pixels below this alpha as empty


def die(msg: str, code: int = 1) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=False, **kw)


def ffprobe(path: str) -> dict:
    proc = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            path,
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        die(f"ffprobe failed for {path}: {proc.stderr.strip() or proc.returncode}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        die(f"ffprobe returned invalid JSON for {path}")


def video_stream(info: dict) -> dict:
    for s in info.get("streams") or []:
        if s.get("codec_type") == "video":
            return s
    die("no video stream found")


def audio_streams(info: dict) -> list[dict]:
    return [s for s in info.get("streams") or [] if s.get("codec_type") == "audio"]


def stream_duration(info: dict, vs: dict) -> float:
    for obj in (vs, info.get("format") or {}):
        d = obj.get("duration")
        if d is not None:
            try:
                return float(d)
            except (TypeError, ValueError):
                pass
    die("could not determine duration")


def parse_fps(vs: dict) -> float:
    for key in ("avg_frame_rate", "r_frame_rate"):
        raw = vs.get(key) or "0/0"
        if "/" in raw:
            a, b = raw.split("/", 1)
            try:
                if float(b) != 0:
                    return float(a) / float(b)
            except ValueError:
                continue
        else:
            try:
                return float(raw)
            except ValueError:
                continue
    return 30.0


def has_alpha(vs: dict) -> bool:
    pix = (vs.get("pix_fmt") or "").lower()
    if any(m in pix for m in ALPHA_PIXFMT_MARKERS):
        return True
    # Some probes expose a dedicated alpha mode on the stream/tags.
    tags = vs.get("tags") or {}
    for k, v in {**tags, **vs}.items():
        if "alpha" in str(k).lower() and str(v).lower() in {"1", "true", "yes"}:
            return True
    return False


def is_aac(streams: list[dict]) -> bool:
    return bool(streams) and all(
        (s.get("codec_name") or "").lower() in {"aac", "mp4a"} for s in streams
    )


def even(n: int) -> int:
    return n if n % 2 == 0 else n + 1


def detect_green_color(overlay: str) -> tuple[int, int, int] | None:
    """Return RGB of a green-screen backdrop, or None if corners are not green."""
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    tmp.close()
    try:
        proc = run(
            [
                "ffmpeg",
                "-y",
                "-i",
                overlay,
                "-frames:v",
                "1",
                "-update",
                "1",
                tmp.name,
            ],
            capture_output=True,
        )
        if proc.returncode != 0 or not os.path.exists(tmp.name) or os.path.getsize(tmp.name) == 0:
            return None
        im = np.array(Image.open(tmp.name).convert("RGB"))
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass

    h, w, _ = im.shape
    s = max(4, min(24, w // 40, h // 40))
    patches = [
        im[0:s, 0:s],
        im[0:s, w - s : w],
        im[h - s : h, 0:s],
        im[h - s : h, w - s : w],
    ]
    samples = np.concatenate([p.reshape(-1, 3) for p in patches], axis=0)
    med = np.median(samples, axis=0)
    r, g, b = (int(x) for x in med)
    # Saturated green: high G, clearly greener than R/B.
    if g >= 180 and g >= r + 60 and g >= b + 60:
        return r, g, b
    return None


def key_filter(rgb: tuple[int, int, int]) -> str:
    color = f"0x{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"
    return (
        f"chromakey=color={color}:similarity={KEY_SIMILARITY}:blend={KEY_BLEND},"
        f"despill=type=green:mix={DESPILL_MIX},"
        "format=rgba"
    )


def union_alpha_bbox(
    overlay: str, pre_vf: str, width: int, height: int
) -> tuple[int, int, int, int]:
    """Return (x, y, w, h) of the non-transparent union across every overlay frame."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        overlay,
        "-an",
        "-vf",
        pre_vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    frame_size = width * height * 4
    min_x, min_y = width, height
    max_x, max_y = -1, -1
    n = 0
    try:
        while True:
            buf = proc.stdout.read(frame_size)
            if not buf:
                break
            if len(buf) < frame_size:
                break
            n += 1
            arr = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 4))
            ys, xs = np.where(arr[:, :, 3] >= ALPHA_BBOX_THRESHOLD)
            if xs.size == 0:
                continue
            min_x = min(min_x, int(xs.min()))
            max_x = max(max_x, int(xs.max()))
            min_y = min(min_y, int(ys.min()))
            max_y = max(max_y, int(ys.max()))
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
        proc.wait()

    if max_x < min_x or n == 0:
        die("overlay is fully transparent (or chroma-key removed everything)")
    if proc.returncode not in (0, None) and max_x < 0:
        err = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", "replace")
        die(f"failed to decode overlay for crop: {err.strip()}")

    min_x = max(0, min_x - BBOX_PAD)
    min_y = max(0, min_y - BBOX_PAD)
    max_x = min(width - 1, max_x + BBOX_PAD)
    max_y = min(height - 1, max_y + BBOX_PAD)
    bw = max_x - min_x + 1
    bh = max_y - min_y + 1
    return min_x, min_y, bw, bh


def scale_to_fit(src_w: int, src_h: int, frame_w: int, frame_h: int) -> tuple[int, int]:
    target_w = max(2, int(round(frame_w * WIDTH_FRAC)))
    height_cap = max(2, int(round(HEIGHT_CAP_REF * frame_h / REF_H)))
    scale = min(target_w / src_w, height_cap / src_h, MAX_UPSCALE)
    # Always allow downscale (scale may be < 1).
    out_w = max(2, even(int(round(src_w * scale))))
    out_h = max(2, even(int(round(src_h * scale))))
    # Re-check cap after rounding.
    if out_h > height_cap:
        scale = height_cap / src_h
        out_w = max(2, even(int(round(src_w * scale))))
        out_h = max(2, even(int(round(src_h * scale))))
    if out_w > target_w:
        scale = target_w / src_w
        out_w = max(2, even(int(round(src_w * scale))))
        out_h = max(2, even(int(round(src_h * scale))))
    return out_w, out_h


def placement(position: str, frame_w: int, frame_h: int, ov_w: int, ov_h: int) -> tuple[int, int]:
    margin = max(0, int(round(BOTTOM_MARGIN_REF * frame_h / REF_H)))
    x = (frame_w - ov_w) // 2
    pos = position.lower()
    if pos == "bottom":
        y = frame_h - margin - ov_h
    elif pos == "top":
        # Keep a little room for Shorts top chrome.
        top_margin = max(48, int(round(80 * frame_h / REF_H)))
        y = top_margin
    elif pos == "center":
        y = (frame_h - ov_h) // 2
    else:
        die(f"unknown --position {position!r} (use bottom, top, or center)")
    y = max(0, min(y, frame_h - ov_h))
    x = max(0, min(x, frame_w - ov_w))
    return x, y


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="add_end_overlay",
        description="Place an overlay video (green-screen or alpha) over the last N seconds of a vertical clip.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  add_end_overlay.py clip.mp4 out.mp4
  add_end_overlay.py clip.mp4 subscribe.mp4 out.mp4
  add_end_overlay.py clip.mp4 out.mp4 --overlay subscribe.mp4 --seconds 10 --position bottom
""",
    )
    p.add_argument("paths", nargs="+", help="INPUT [OVERLAY] OUTPUT")
    p.add_argument("--overlay", dest="overlay_opt", help="overlay video (default: built-in subscribe graphic)")
    p.add_argument("--seconds", type=float, default=10.0, help="how many seconds at the end to cover (default: 10)")
    p.add_argument(
        "--position",
        default="bottom",
        choices=("bottom", "top", "center"),
        help="where to place the overlay (default: bottom)",
    )
    args = p.parse_args(argv)

    paths = args.paths
    if len(paths) == 2:
        args.input, args.output = paths
        args.overlay = args.overlay_opt or str(DEFAULT_OVERLAY)
    elif len(paths) == 3:
        if args.overlay_opt:
            die("pass the overlay either as a positional argument or as --overlay, not both")
        args.input, args.overlay, args.output = paths
    else:
        die("expected INPUT [OVERLAY] OUTPUT")

    if args.seconds <= 0:
        die("--seconds must be positive")
    return args


def build(args: argparse.Namespace) -> None:
    inp, ov, outp = args.input, args.overlay, args.output
    for label, path in (("input", inp), ("overlay", ov)):
        if not os.path.isfile(path):
            die(f"{label} not found: {path}")

    out_dir = os.path.dirname(os.path.abspath(outp))
    if out_dir and not os.path.isdir(out_dir):
        die(f"output directory does not exist: {out_dir}")

    clip_info = ffprobe(inp)
    ov_info = ffprobe(ov)
    clip_vs = video_stream(clip_info)
    ov_vs = video_stream(ov_info)
    clip_a = audio_streams(clip_info)
    ov_a = audio_streams(ov_info)

    clip_w = int(clip_vs["width"])
    clip_h = int(clip_vs["height"])
    ov_w = int(ov_vs["width"])
    ov_h = int(ov_vs["height"])
    clip_dur = stream_duration(clip_info, clip_vs)
    ov_dur = stream_duration(ov_info, ov_vs)
    clip_fps = parse_fps(clip_vs) or 60.0

    n_sec = min(float(args.seconds), clip_dur)
    start = clip_dur - n_sec

    alpha = has_alpha(ov_vs)
    green = None if alpha else detect_green_color(ov)
    if alpha:
        pre_vf = "format=rgba"
        key_note = "using embedded alpha"
    elif green:
        pre_vf = key_filter(green)
        key_note = f"chroma-key #{green[0]:02X}{green[1]:02X}{green[2]:02X}"
    else:
        pre_vf = "format=rgba"
        key_note = "no alpha and no green screen detected; compositing opaque"

    print(f"clip     {clip_w}x{clip_h}  {clip_dur:.3f}s  {clip_fps:.3f} fps")
    print(f"overlay  {ov_w}x{ov_h}  {ov_dur:.3f}s  alpha={alpha}")
    print(f"key      {key_note}")

    x0, y0, bw, bh = union_alpha_bbox(ov, pre_vf, ov_w, ov_h)
    sw, sh = scale_to_fit(bw, bh, clip_w, clip_h)
    ox, oy = placement(args.position, clip_w, clip_h, sw, sh)

    print(f"crop     {bw}x{bh} at ({x0},{y0})  ->  {sw}x{sh}")
    print(f"place    {args.position} at ({ox},{oy}), covers last {n_sec:.3f}s (from {start:.3f}s)")

    # Timing: if overlay is shorter than the window, hold the last frame; if longer, trim.
    if ov_dur + 1e-4 < n_sec:
        hold = n_sec - ov_dur
        time_vf = f"fps={clip_fps:.6f},tpad=stop_mode=clone:stop_duration={hold:.6f}"
        time_note = f"play {ov_dur:.3f}s then hold last frame for {hold:.3f}s"
        use_trim = False
    else:
        time_vf = f"trim=duration={n_sec:.6f},setpts=PTS-STARTPTS,fps={clip_fps:.6f}"
        time_note = f"trim overlay to {n_sec:.3f}s"
        use_trim = True
        hold = 0.0
    print(f"timing   {time_note}")

    # Shift overlay timestamps so the first frame lands at `start`.
    vf = (
        f"{pre_vf},"
        f"crop={bw}:{bh}:{x0}:{y0},"
        f"scale={sw}:{sh}:flags=lanczos,"
        f"{time_vf},"
        f"setpts=PTS+{start:.6f}/TB"
    )

    fc = f"[1:v]{vf}[ov];[0:v][ov]overlay=x={ox}:y={oy}:eof_action=pass:format=auto[v]"

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        inp,
        "-i",
        ov,
        "-filter_complex",
        fc,
        "-map",
        "[v]",
    ]

    # Audio: mix overlay audio in if it exists; otherwise copy (or transcode to AAC).
    if ov_a:
        start_ms = int(round(start * 1000))
        # adelay needs a delay per channel; `all=1` covers any layout.
        # Trim/pad so the mix lasts exactly as long as the clip.
        if use_trim:
            a_ov = (
                f"[1:a]atrim=duration={n_sec:.6f},asetpts=PTS-STARTPTS,"
                f"adelay={start_ms}|{start_ms}:all=1,apad[oa]"
            )
        else:
            a_ov = f"[1:a]adelay={start_ms}|{start_ms}:all=1,apad[oa]"
        if clip_a:
            fc_a = f"{fc};{a_ov};[0:a][oa]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[a]"
            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                inp,
                "-i",
                ov,
                "-filter_complex",
                fc_a,
                "-map",
                "[v]",
                "-map",
                "[a]",
            ]
            audio_args = ["-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2"]
            print("audio    mixing overlay audio under the clip")
        else:
            # Clip is silent — keep (delayed) overlay audio only.
            fc_a = f"{fc};{a_ov}"
            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                inp,
                "-i",
                ov,
                "-filter_complex",
                fc_a,
                "-map",
                "[v]",
                "-map",
                "[oa]",
            ]
            audio_args = ["-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2"]
            print("audio    overlay audio only (clip has none)")
    elif clip_a:
        cmd += ["-map", "0:a"]
        if is_aac(clip_a):
            audio_args = ["-c:a", "copy"]
            print("audio    copied from clip (no overlay audio)")
        else:
            audio_args = ["-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2"]
            print("audio    transcoded to AAC (no overlay audio)")
    else:
        audio_args = []
        print("audio    none")

    video_args = [
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "slow",
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
    ]
    cmd += video_args + audio_args + ["-movflags", "+faststart", outp]

    print("ffmpeg   " + " ".join(cmd))
    proc = run(cmd)
    if proc.returncode != 0:
        die(f"ffmpeg failed with exit code {proc.returncode}")

    # Quick verification
    out_info = ffprobe(outp)
    out_vs = video_stream(out_info)
    out_dur = stream_duration(out_info, out_vs)
    size = os.path.getsize(outp)
    print(f"wrote    {outp}")
    print(f"         {int(out_vs['width'])}x{int(out_vs['height'])}  {out_dur:.3f}s  {size} bytes")
    if abs(out_dur - clip_dur) > 0.05:
        print(
            f"warning: output duration {out_dur:.3f}s differs from input {clip_dur:.3f}s",
            file=sys.stderr,
        )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    build(args)


if __name__ == "__main__":
    main()
