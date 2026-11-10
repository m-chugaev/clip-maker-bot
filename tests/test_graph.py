from clipmaker.graph import (
    Crop,
    OverlaySpec,
    build_graph,
    encode_args,
    escape_filter_path,
    fit_crop,
    overlay_timing,
    render_command,
)


def _graph(crop, overlay=None, duration=20.0):
    return build_graph(
        src_w=1920,
        src_h=1080,
        crop=crop,
        trim_start=2,
        duration=duration,
        ass_path="/tmp/subs.ass",
        fonts_dir="/tmp/fonts",
        overlay=overlay,
        has_audio=True,
    )


def test_webcam_layout_is_vertical_without_blur():
    crop = Crop(0, 314, 397, 223)
    x, y, w, h = fit_crop(crop, 1920, 1080)
    graph = _graph(crop)
    assert f"crop={w}:{h}:{x}:{y}" in graph
    assert "scale=1080:720:flags=lanczos" in graph
    assert "scale=-2:1200:flags=lanczos" in graph
    assert "crop=1080:1200:(iw-1080)/2:0" in graph
    assert "vstack=inputs=2" in graph
    assert "split=2" in graph
    assert "fps=60" in graph
    assert "ass=/tmp/subs.ass:fontsdir=/tmp/fonts" in graph
    assert "boxblur" not in graph
    assert "gblur" not in graph
    assert "pad=" not in graph
    assert "scale=1920:1080" not in graph


def test_crop_scales_from_reference_frame():
    crop = Crop(0, 314, 397, 223, ref_width=1920, ref_height=1080)
    x, y, w, h = fit_crop(crop, 1280, 720)
    graph = build_graph(
        src_w=1280,
        src_h=720,
        crop=crop,
        trim_start=0,
        duration=8,
        ass_path=None,
        fonts_dir=None,
        overlay=None,
        has_audio=True,
    )
    assert f"crop={w}:{h}:{x}:{y}" in graph


def test_no_webcam_covers_full_frame():
    graph = _graph(Crop(0, 0, 0, 0, no_webcam=True))
    assert "vstack" not in graph
    assert "split=2" not in graph
    assert "scale=-2:1920:flags=lanczos" in graph
    assert "crop=1080:1920:(iw-1080)/2:0" in graph
    assert "boxblur" not in graph


def test_overlay_chroma_and_end_alignment():
    head, shown, delay = overlay_timing(20, 6.2)
    assert (head, shown, delay) == (0.0, 6.2, 13.8)
    short_head, short_shown, short_delay = overlay_timing(4, 6.2)
    assert short_head == 2.2
    assert short_shown == 4
    assert short_delay == 0
    spec = OverlaySpec(
        margin=260,
        asset_duration=6.2,
        crop_x=548,
        crop_y=348,
        crop_w=836,
        crop_h=592,
    )
    graph = _graph(Crop(0, 314, 400, 224), overlay=spec, duration=20)
    assert "chromakey=0x00FF00:0.12:0.08" in graph
    assert "despill=type=green" in graph
    assert "y=H-h-260" in graph
    assert "setpts=PTS-STARTPTS+13.800/TB" in graph
    assert "crop=836:592:548:348" in graph
    assert "[1:v]" in graph


def test_missing_audio_uses_silence():
    graph = build_graph(
        src_w=1920,
        src_h=1080,
        crop=None,
        trim_start=0,
        duration=3,
        ass_path=None,
        fonts_dir=None,
        overlay=None,
        has_audio=False,
    )
    assert "anullsrc=sample_rate=48000:channel_layout=stereo" in graph


def test_encode_and_command():
    args = encode_args(18, "slow")
    assert args[args.index("-crf") + 1] == "18"
    assert args[args.index("-preset") + 1] == "slow"
    assert "libx264" in args
    assert "aac" in args
    assert args[args.index("-r") + 1] == "60"
    assert "yuv420p" in args
    graph = _graph(Crop(0, 293, 445, 251))
    cmd = render_command("ffmpeg", "in.mp4", "out.mp4", graph, 18, "slow", 12, "overlay.mp4")
    assert isinstance(cmd, list)
    assert cmd[0] == "ffmpeg"
    assert "in.mp4" in cmd
    assert "overlay.mp4" in cmd
    assert cmd[cmd.index("-crf") + 1] == "18"
    assert cmd[cmd.index("-preset") + 1] == "slow"
    assert cmd[cmd.index("-filter_complex") + 1] == graph
    assert "[vout]" in cmd and "[aout]" in cmd


def test_filter_path_escape():
    assert escape_filter_path("/tmp/sub:s.ass") == r"/tmp/sub\:s.ass"
