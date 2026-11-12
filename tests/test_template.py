from pathlib import Path

from clipmaker.edit import plan_edit
from clipmaker.ffmpeg_util import probe_media, resolve_ffmpeg, run_ffmpeg
from clipmaker.graph import (
    Crop,
    OverlaySpec,
    build_template_graph,
    render_template_command,
    zoom_filter,
)
from clipmaker.subs import Word
from clipmaker.titlecard import render_title_png, title_layout


def _rows(plan):
    return [
        (segment.kind, segment.start, segment.end, segment.zoom, segment.face, segment.fade_in)
        for segment in plan.segments
    ]


def test_zoom_matches_the_reference_crops():
    assert zoom_filter(1.12, False) == "scale=1210:2150:flags=lanczos,crop=1080:1920:65:115,setsar=1,format=yuv420p"
    assert zoom_filter(1.10, False) == "scale=1188:2112:flags=lanczos,crop=1080:1920:54:96,setsar=1,format=yuv420p"
    assert zoom_filter(1.65, True) == "scale=1782:3168:flags=lanczos,crop=1080:1920:351:0,setsar=1,format=yuv420p"


def test_template_graph_has_the_hook_flash_and_ending():
    words = [
        Word(0.2, 0.4, "hello"),
        Word(0.4, 0.6, "there"),
        Word(0.6, 0.8, "friend"),
        Word(1.2, 1.5, "boom"),
    ]
    plan = plan_edit(words, 12)
    graph = build_template_graph(
        src_w=1920,
        src_h=1080,
        crop=Crop(0, 314, 397, 223),
        segments=_rows(plan),
        ass_path="/tmp/subs.ass",
        fonts_dir="/tmp/fonts",
        title=True,
        overlay=OverlaySpec(margin=260, asset_duration=8),
        has_audio=True,
        duration=plan.duration,
    )
    hook_audio = graph.split("[a0]")[0]
    assert "afade=t=in" not in hook_audio
    assert "afade=t=out" in hook_audio
    assert "highpass=f=80" in graph
    assert "trim=duration=0.083333" in graph
    assert "force_original_aspect_ratio=increase" in graph
    assert "scale=1080:720" in graph
    assert "vstack=inputs=2" in graph
    assert "enable='lt(t,3.000)'" in graph
    assert "chromakey=0x00FF00:0.12:0.08" in graph
    assert "crop=1080:1920:351:0" in graph
    assert "[2:v]" in graph


def test_title_stays_large_and_wraps_instead_of_shrinking(tmp_path: Path):
    font = Path("assets/fonts/Bangers-Regular.ttf")
    size, lines = title_layout("HE WALKED INTO THE FIRE", font)
    assert size == 120
    assert lines == ["HE WALKED INTO THE FIRE"]
    long_size, long_lines = title_layout("MIGHT HAVE A PROBLEM WITH ROAD RAGE I", font)
    assert long_size >= 100
    assert len(long_lines) == 2
    assert all(long_lines)
    wrapped = tmp_path / "wrapped.tiff"
    render_title_png("MIGHT HAVE A PROBLEM WITH ROAD RAGE I", wrapped, font)


def test_title_png_sits_on_the_seam(tmp_path: Path):
    font = Path("assets/fonts/Bangers-Regular.ttf")
    dest = tmp_path / "hook.tiff"
    render_title_png("HE WALKED INTO THE FIRE", dest, font)
    from PIL import Image

    image = Image.open(dest)
    assert image.size == (1080, 1920)
    bbox = image.getchannel("A").getbbox()
    assert bbox is not None
    assert 620 <= (bbox[1] + bbox[3]) / 2 <= 820
    assert bbox[2] - bbox[0] <= 1080


def test_template_renders_a_short_stack(tmp_path: Path):
    ffmpeg = resolve_ffmpeg("ffmpeg")
    source = tmp_path / "src.mp4"
    run_ffmpeg(
        [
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
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(source),
        ],
        timeout=60,
    )
    words = [
        Word(0.30, 0.55, "hello"),
        Word(0.55, 0.80, "world"),
        Word(1.10, 1.30, "this"),
        Word(1.30, 1.55, "is"),
        Word(1.55, 1.90, "fine"),
    ]
    plan = plan_edit(words, 4)
    title = tmp_path / "hook.tiff"
    render_title_png(plan.title, title, Path("assets/fonts/Bangers-Regular.ttf"))
    graph = build_template_graph(
        src_w=1920,
        src_h=1080,
        crop=Crop(0, 314, 397, 223),
        segments=_rows(plan),
        ass_path=None,
        fonts_dir=None,
        title=True,
        overlay=None,
        has_audio=True,
        duration=plan.duration,
    )
    output = tmp_path / "clip.mp4"
    run_ffmpeg(
        render_template_command(
            ffmpeg,
            str(source),
            str(output),
            graph,
            30,
            "ultrafast",
            plan.duration,
            str(title),
            None,
        ),
        timeout=180,
        duration=plan.duration,
    )
    info = probe_media(ffmpeg, output)
    assert (info.width, info.height) == (1080, 1920)
    assert abs(info.fps - 60) < 0.2
    assert info.has_audio
    assert abs(info.duration - plan.duration) < 0.2
