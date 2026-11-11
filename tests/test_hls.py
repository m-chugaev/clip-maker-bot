import time
from pathlib import Path

import pytest

from clipmaker.download import _Part, download_section, download_segment_files
from clipmaker.errors import ClipError
from clipmaker.ffmpeg_util import MediaInfo
from clipmaker.hls import choose_variant, parse_playlist, select_segments

PLAYLIST = """#EXTM3U
#EXT-X-VERSION:3
#EXT-X-TARGETDURATION:10
#EXT-X-MAP:URI="init.mp4"
#EXTINF:10.0,
seg0.ts
#EXT-X-BYTERANGE:1000@50
#EXTINF:10.0,
seg1.ts
#EXTINF:6.5,
subdir/seg2.ts
#EXT-X-ENDLIST
"""

MASTER = """#EXTM3U
#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="a",NAME="audio",URI="audio.m3u8"
#EXT-X-STREAM-INF:BANDWIDTH=800000,RESOLUTION=640x360
360p.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=3000000,RESOLUTION=1920x1080
1080p.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=8000000,RESOLUTION=2560x1440
1440p.m3u8
"""


def test_select_segments_keeps_only_the_overlapping_window():
    media = parse_playlist(PLAYLIST, "https://cdn.example/vod/index.m3u8")
    assert not hasattr(media, "variants")
    span = select_segments(media, 12, 22)
    assert span.origin == pytest.approx(10)
    assert [item.url for item in span.segments] == [
        "https://cdn.example/vod/seg1.ts",
        "https://cdn.example/vod/subdir/seg2.ts",
    ]
    assert span.segments[0].byterange == (1000, 50)
    assert span.init_url == "https://cdn.example/vod/init.mp4"
    assert span.covered_end == pytest.approx(26.5)


def test_select_segments_treats_the_boundary_as_the_next_segment():
    media = parse_playlist(PLAYLIST, "https://cdn.example/vod/index.m3u8")
    span = select_segments(media, 10, 20)
    assert [item.url.rsplit("/", 1)[-1] for item in span.segments] == ["seg1.ts"]
    with pytest.raises(ClipError):
        select_segments(media, 40, 50)


def test_late_vod_window_does_not_include_the_opening_segments():
    lines = ["#EXTM3U"]
    for index in range(40):
        lines.append("#EXTINF:3600.0,")
        lines.append(f"{index}.ts")
    lines.append("#EXT-X-ENDLIST")
    media = parse_playlist("\n".join(lines), "https://cdn.example/vod/index.m3u8")
    start = 30 * 3600 + 12 * 60 + 50
    span = select_segments(media, start, start + 47)
    assert [item.url.rsplit("/", 1)[-1] for item in span.segments] == ["30.ts"]
    assert span.origin == pytest.approx(30 * 3600)


def test_master_playlist_picks_the_best_variant_at_or_below_1080():
    master = parse_playlist(MASTER, "https://cdn.example/vod/master.m3u8")
    assert choose_variant(master) == "https://cdn.example/vod/1080p.m3u8"
    assert master.audio_url == "https://cdn.example/vod/audio.m3u8"
    tall = parse_playlist(
        "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=100,RESOLUTION=2560x1440\nbig.m3u8\n"
        "#EXT-X-STREAM-INF:BANDWIDTH=50,RESOLUTION=1920x1080\nmid.m3u8\n",
        "https://cdn.example/a.m3u8",
    )
    assert choose_variant(tall).endswith("/mid.m3u8")
    only_tall = parse_playlist(
        "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=100,RESOLUTION=2560x1440\nbig.m3u8\n"
        "#EXT-X-STREAM-INF:BANDWIDTH=900,RESOLUTION=3840x2160\nhuge.m3u8\n",
        "https://cdn.example/a.m3u8",
    )
    assert choose_variant(only_tall).endswith("/big.m3u8")


def test_download_section_fetches_only_matching_segments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    playlist = """#EXTM3U
#EXTINF:10.0,
https://cdn.example/0.ts
#EXTINF:10.0,
https://cdn.example/1.ts
#EXTINF:10.0,
https://cdn.example/2.ts
#EXT-X-ENDLIST
"""
    seen: dict[str, object] = {}

    monkeypatch.setattr("clipmaker.download.resolve_media_urls", lambda *args, **kwargs: ["https://cdn.example/v.m3u8"])
    monkeypatch.setattr("clipmaker.download.fetch_text", lambda url: playlist)

    def grab(parts, **kwargs):
        seen["urls"] = [part.url for part in parts]
        seen["progress"] = []
        for index, part in enumerate(parts, start=1):
            part.dest.parent.mkdir(parents=True, exist_ok=True)
            part.dest.write_bytes(b"seg")
            if kwargs["on_count"]:
                kwargs["on_count"](index, len(parts))

    def ffmpeg(cmd, timeout, **kwargs):
        seen["ffmpeg"] = cmd
        Path(cmd[-1]).write_bytes(b"mp4")

    monkeypatch.setattr("clipmaker.download.download_segment_files", grab)
    monkeypatch.setattr("clipmaker.download.run_ffmpeg", ffmpeg)
    monkeypatch.setattr(
        "clipmaker.download.run_yt_dlp",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("yt-dlp fallback")),
    )
    notes: list[str] = []

    def on_progress(percent, detail=None):
        notes.append(detail or "")

    result = download_section(
        url="https://www.twitch.tv/videos/1",
        start=12,
        end=18,
        directory=tmp_path,
        pad=0,
        tail=0,
        vod_duration=1000,
        ffmpeg_probe=lambda path: MediaInfo(1920, 1080, 6, 60, True, 0),
        ffmpeg="/usr/bin/ffmpeg",
        on_progress=on_progress,
    )
    assert seen["urls"] == ["https://cdn.example/1.ts"]
    assert "-ss" in seen["ffmpeg"]
    offset = seen["ffmpeg"][seen["ffmpeg"].index("-ss") + 1]
    assert offset == "2.000"
    assert notes == ["1/1"]
    assert result.trim_start == pytest.approx(0)
    assert result.duration == pytest.approx(6)
    assert result.path == tmp_path / "section.mp4"
    assert not (tmp_path / "parts").exists()


def test_segment_stall_aborts_without_waiting_for_the_wall_clock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def hang(http, part, stop, touch, deadline):
        while not stop.is_set():
            time.sleep(0.05)
        raise ClipError("таймаут скачивания")

    monkeypatch.setattr("clipmaker.download._fetch_part", hang)
    started = time.monotonic()
    with pytest.raises(ClipError, match="таймаут скачивания"):
        download_segment_files(
            [_Part("https://cdn.example/a.ts", tmp_path / "a.ts")],
            stall_timeout=0.3,
            deadline=time.monotonic() + 30,
        )
    assert time.monotonic() - started < 3
