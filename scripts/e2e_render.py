from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clipmaker.config import load_settings
from clipmaker.download import download_section
from clipmaker.ffmpeg_util import (
    parse_ffmpeg_probe,
    probe_media,
    resolve_ffmpeg,
    run_ffmpeg,
)
from clipmaker.graph import Crop
from clipmaker.pipeline import render_source
from clipmaker.subs import Word

VOD = "https://www.twitch.tv/videos/2922492005"
VOD_START = 6186.0
VOD_END = 6194.0
FONT_URL = "https://github.com/google/fonts/raw/main/ofl/anton/Anton-Regular.ttf"


def ensure_font(path: Path) -> None:
    if path.is_file() and path.stat().st_size > 1000:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-fsSL", "-o", str(path), FONT_URL], check=True)


def make_synthetic(ffmpeg: str, dest: Path) -> None:
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=0x0000B4:s=1920x1080:r=30:d=4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=4",
        "-filter_complex",
        "[0:v]drawbox=x=0:y=314:w=397:h=223:color=magenta:t=fill[v]",
        "-map",
        "[v]",
        "-map",
        "1:a",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(dest),
    ]
    run_ffmpeg(cmd, timeout=120)


def frame_rgb(ffmpeg: str, path: Path, at: float) -> tuple[bytes, int, int]:
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{at:.3f}",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise SystemExit(proc.stderr.decode("utf-8", "replace")[-400:])
    info = probe_media(ffmpeg, path)
    expected = info.width * info.height * 3
    if len(proc.stdout) < expected:
        raise SystemExit(f"short frame {len(proc.stdout)} < {expected}")
    return proc.stdout[:expected], info.width, info.height


def pixel(buf: bytes, width: int, x: int, y: int) -> tuple[int, int, int]:
    index = (y * width + x) * 3
    return buf[index], buf[index + 1], buf[index + 2]


def assert_geometry(ffmpeg: str, path: Path) -> None:
    proc = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    info = parse_ffmpeg_probe(proc.stderr)
    if (info.width, info.height) != (1080, 1920):
        raise SystemExit(f"size {info.width}x{info.height}")
    if abs(info.fps - 60) > 0.2:
        raise SystemExit(f"fps {info.fps}")
    if not info.has_audio:
        raise SystemExit("no audio")
    print(f"geometry {info.width}x{info.height} fps={info.fps:.2f} dur={info.duration:.2f}")


def _yellow_title(buf: bytes, width: int) -> int:
    count = 0
    for y in range(640, 820):
        for x in range(80, 1000, 4):
            red, green, blue = pixel(buf, width, x, y)
            if red > 200 and green > 120 and green > blue:
                count += 1
    return count


def assert_synthetic_picture(ffmpeg: str, path: Path, shot: Path) -> None:
    info = probe_media(ffmpeg, path)
    hook_at = min(1.6, max(0.2, info.duration * 0.25))
    after = min(max(hook_at + 0.5, 3.4), max(hook_at + 0.4, info.duration - 0.2))
    end_at = max(0.2, info.duration - 0.35)
    hook, width, _height = frame_rgb(ffmpeg, path, hook_at)
    later, _, _ = frame_rgb(ffmpeg, path, after)
    end, _, _ = frame_rgb(ffmpeg, path, end_at)
    shot.mkdir(parents=True, exist_ok=True)
    for name, at in (("hook.png", hook_at), ("after.png", after), ("end.png", end_at)):
        run_ffmpeg(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{at:.3f}",
                "-i",
                str(path),
                "-frames:v",
                "1",
                str(shot / name),
            ],
            timeout=60,
        )
    cam = pixel(hook, width, 540, 200)
    game = pixel(hook, width, 540, 1400)
    if cam[0] < 150 or cam[2] < 150 or cam[1] > 80:
        raise SystemExit(f"webcam crop is not magenta: {cam}")
    if not (game[2] > 120 and game[0] < 80 and game[1] < 80):
        raise SystemExit(f"game area is not blue: {game}")
    hook_yellow = _yellow_title(hook, width)
    later_yellow = _yellow_title(later, width)
    if hook_yellow < 30 or hook_yellow < later_yellow:
        raise SystemExit(f"hook title missing hook={hook_yellow} later={later_yellow}")
    green = 0
    other = 0
    samples = 0
    for y in range(1500, 1880, 6):
        for x in range(200, 880, 6):
            red, green_c, blue = pixel(end, width, x, y)
            samples += 1
            if green_c > 170 and red < 90 and blue < 90:
                green += 1
            elif red > 170 or green_c > 170:
                other += 1
    if green > samples * 0.15 or other < 20:
        raise SystemExit(f"overlay chroma failed green={green} other={other} samples={samples}")
    print(f"synthetic ok title={hook_yellow} overlay_other={other} green={green}")


def render_twitch(ffmpeg: str, settings, work: Path) -> None:
    section = download_section(
        url=VOD,
        start=VOD_START,
        end=VOD_END,
        directory=work / "twitch",
        pad=settings.section_pad_seconds,
        tail=settings.section_tail_seconds,
        vod_duration=None,
        ffmpeg_probe=lambda path: probe_media(ffmpeg, path),
        ffmpeg=ffmpeg,
    )
    info = probe_media(ffmpeg, section.path)
    print(
        f"twitch section {info.width}x{info.height} file={info.duration:.2f}s "
        f"trim={section.trim_start:.2f} dur={section.duration:.2f}"
    )
    output = render_source(
        ffmpeg=ffmpeg,
        source=section.path,
        src_w=info.width,
        src_h=info.height,
        has_audio=info.has_audio,
        trim_start=section.trim_start,
        duration=section.duration,
        crop=Crop(0, 314, 397, 223, ref_width=info.width, ref_height=info.height),
        overlay=False,
        settings=settings,
        work=work / "twitch-render",
        title="realkatieb",
    )
    assert_geometry(ffmpeg, output)
    ass = (work / "twitch-render" / "subs.ass").read_text(encoding="utf-8")
    events = [line for line in ass.splitlines() if line.startswith("Dialogue:")]
    if len(events) < 4:
        raise SystemExit(f"expected burned words, events={len(events)}")
    if "fucking" in ass.lower():
        raise SystemExit("swear leaked into ass")
    print(f"twitch ok events={len(events)} -> {output}")


def main() -> None:
    font = ROOT / "assets" / "fonts" / "Anton-Regular.ttf"
    ensure_font(font)
    work = Path(tempfile.mkdtemp(prefix="clip-e2e-"))
    settings = load_settings(
        {
            "BOT_TOKEN": "e2e",
            "ALLOWED_USER_IDS": "1",
            "WHISPER_MODEL": "tiny",
            "WHISPER_LANGUAGE": "en",
            "VIDEO_CRF": "18",
            "VIDEO_PRESET": "slow",
            "DATA_DIR": str(work / "data"),
            "TEMP_DIR": str(work / "tmp"),
            "SUBSCRIBE_OVERLAY": "0",
        },
        root=ROOT,
    )
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = resolve_ffmpeg(None, ROOT)
    print(f"ffmpeg {ffmpeg}")
    synthetic = work / "synthetic.mp4"
    make_synthetic(ffmpeg, synthetic)
    info = probe_media(ffmpeg, synthetic)
    words = [
        Word(0.30, 0.55, "hello"),
        Word(0.55, 0.80, "world"),
        Word(1.10, 1.30, "this"),
        Word(1.30, 1.55, "is"),
        Word(1.55, 1.90, "fine"),
    ]
    output = render_source(
        ffmpeg=ffmpeg,
        source=synthetic,
        src_w=info.width,
        src_h=info.height,
        has_audio=info.has_audio,
        trim_start=0,
        duration=info.duration,
        crop=Crop(0, 314, 397, 223),
        overlay=True,
        settings=settings,
        work=work / "synthetic-render",
        title="sample",
        words=words,
    )
    assert_geometry(ffmpeg, output)
    assert_synthetic_picture(ffmpeg, output, Path("/tmp/clip-e2e-frames"))
    render_twitch(ffmpeg, settings, work)
    print(f"e2e work {work}")


if __name__ == "__main__":
    main()
