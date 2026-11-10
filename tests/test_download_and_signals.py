import pytest

from clipmaker.download import (
    audio_download_command,
    metadata_command,
    parse_metadata,
    resolve_trim,
    section_download_command,
    yt_dlp_error_line,
)
from clipmaker.ffmpeg_util import parse_ffmpeg_probe
from clipmaker.chat import consume_edges, walk_chat
from clipmaker.loudness import parse_astats
from clipmaker.moments import ChatMessage, button_label, is_laugh, propose_candidates
from clipmaker.overlay import bbox_non_green, pad_even_crop
from clipmaker.pipeline import video_bitrate_for_limit
from clipmaker.rank import apply_ranking, parse_rank_response
from clipmaker.moments import Candidate

import numpy as np


PROBE = """
Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'clip.mp4':
  Duration: 00:00:12.30, start: 0.000000, bitrate: 5000 kb/s
  Stream #0:0[0x1](und): Video: h264 (Main), yuv420p(tv, bt709, progressive), 1920x1080, 4800 kb/s, 60 fps, 60 tbr
  Stream #0:1[0x2](und): Audio: aac (LC), 48000 Hz, stereo, fltp, 160 kb/s
"""


def test_probe_parser():
    info = parse_ffmpeg_probe(PROBE)
    assert (info.width, info.height) == (1920, 1080)
    assert info.fps == 60
    assert info.duration == 12.3
    assert info.has_audio is True
    assert info.start_time == 0


def test_section_command_is_only_the_padded_window():
    cmd, padded_start, padded_end = section_download_command(
        "python",
        "https://www.twitch.tv/videos/15",
        100,
        110,
        "out.%(ext)s",
        pad=2,
        tail=0.25,
        ffmpeg="/opt/clip/assets/bin/ffmpeg",
    )
    assert cmd[cmd.index("--download-sections") + 1] == "*00:01:38.000-00:01:50.250"
    assert cmd[cmd.index("--ffmpeg-location") + 1] == "/opt/clip/assets/bin/ffmpeg"
    assert padded_start == 98
    assert padded_end == 110.25
    assert isinstance(cmd, list)
    assert "https://www.twitch.tv/videos/15" in cmd
    joined = " ".join(cmd)
    assert "--live-from-start" not in joined


def test_resolve_trim_exact_pad_and_preroll():
    trim, duration = resolve_trim(
        range_start=100,
        range_end=110,
        padded_start=98,
        padded_end=110.25,
        file_duration=12.30,
        file_start=0,
    )
    assert duration == pytest.approx(10)
    assert trim == pytest.approx(2)
    trim, duration = resolve_trim(
        range_start=100,
        range_end=110,
        padded_start=98,
        padded_end=110.25,
        file_duration=14.25,
        file_start=0,
    )
    assert trim == pytest.approx(4)
    assert duration == pytest.approx(10)


def test_resolve_trim_rejects_short_file():
    with pytest.raises(Exception):
        resolve_trim(
            range_start=100,
            range_end=110,
            padded_start=98,
            padded_end=110.25,
            file_duration=8,
            file_start=0,
        )


def test_audio_section_does_not_set_merge_format():
    cmd, _start, _end = section_download_command(
        "python",
        "https://www.twitch.tv/videos/15",
        10,
        20,
        "audio.%(ext)s",
        pad=0,
        tail=0,
        audio_only=True,
        ffmpeg="/opt/clip/assets/bin/ffmpeg",
    )
    assert "--merge-output-format" not in cmd
    assert "--download-sections" in cmd


def test_every_yt_dlp_command_sets_ffmpeg_location():
    ffmpeg = "/Users/me/clip-maker-bot/assets/bin/ffmpeg"
    section, _start, _end = section_download_command(
        "python",
        "https://www.twitch.tv/videos/15",
        1,
        2,
        "section.%(ext)s",
        pad=0,
        tail=0,
        ffmpeg=ffmpeg,
    )
    audio = audio_download_command("python", "https://www.twitch.tv/videos/15", "full.%(ext)s", ffmpeg=ffmpeg)
    meta = metadata_command("python", "https://www.twitch.tv/videos/15", ffmpeg=ffmpeg)
    for cmd in (section, audio, meta):
        assert cmd[cmd.index("--ffmpeg-location") + 1] == ffmpeg


def test_yt_dlp_error_prefers_missing_ffmpeg_over_part_file():
    stderr = "\n".join(
        [
            "ERROR: m3u8 download detected but ffmpeg could not be found. Please install ffmpeg",
            "ERROR: unable to download video data: [Errno 2] No such file or directory: '/tmp/section.mp4.part'",
        ]
    )
    line = yt_dlp_error_line(stderr)
    assert "ffmpeg could not be found" in line
    assert ".part" not in line
    assert yt_dlp_error_line("WARNING: x\nERROR: video is private\n") == "ERROR: video is private"
    assert yt_dlp_error_line("", "plain failure") == "plain failure"


def test_metadata_line():
    meta = parse_metadata("v2922492005\x1f15808\x1frealkatieb\x1f1080\n")
    assert meta.video_id == "2922492005"
    assert meta.channel == "realkatieb"
    assert meta.duration == 15808
    assert meta.height == 1080


def test_astats_parser():
    sample = """
[Parsed_ametadata_3 @ 0x1] frame:0 pts:0 pts_time:0
[Parsed_ametadata_3 @ 0x1] lavfi.astats.Overall.RMS_level=-50.324639
[Parsed_ametadata_3 @ 0x1] frame:1 pts:8000 pts_time:1
[Parsed_ametadata_3 @ 0x1] lavfi.astats.Overall.RMS_level=-inf
"""
    times, levels = parse_astats(sample)
    assert times == [0.0, 1.0]
    assert levels[0] == pytest.approx(-50.324639)
    assert levels[1] == -120.0


def test_laugh_tokens():
    assert is_laugh("KEKW")
    assert is_laugh("LMAOOOO")
    assert is_laugh("OMEGALUL")
    assert is_laugh("ICANT")
    assert is_laugh("I can't")
    assert is_laugh("lol")
    assert not is_laugh("hello")
    assert not is_laugh("glass")
    assert not is_laugh("class")


def test_candidates_follow_chat_and_loudness_spike():
    messages = []
    for second in range(0, 300):
        messages.append(ChatMessage(second, "a", "hi"))
    for second in range(120, 150):
        for _ in range(8):
            messages.append(ChatMessage(second, "b", "KEKW"))
    times = [float(second) for second in range(300)]
    levels = [-40.0 for _ in times]
    for second in range(120, 150):
        levels[second] = -8.0
    candidates = propose_candidates(messages, times, levels, 300, limit=3)
    assert candidates
    assert any(item.start <= 140 <= item.end for item in candidates)
    assert candidates[0].score >= candidates[-1].score
    assert len(button_label(candidates[0])) <= 60


def test_chat_offset_walk_dedupes_and_advances():
    page = []
    for index in range(40):
        page.append(
            {
                "node": {
                    "id": f"id-{index}",
                    "contentOffsetSeconds": 10 if index < 20 else 11,
                    "commenter": {"login": "u"},
                    "message": {"fragments": [{"text": "KEKW"}]},
                }
            }
        )

    def fetch(offset: int):
        if offset <= 10:
            return page
        if offset == 11:
            return page
        return []

    messages = walk_chat(fetch, 0, 30, max_pages=20)
    assert len(messages) == 40
    assert messages[0].text == "KEKW"
    assert messages[-1].t == 11
    new, last = consume_edges(page, set(), [], 0, 30)
    assert new == 40
    assert last == 11


def test_rank_parser_reorders_without_dropping():
    raw = '```json\n{"picks":[{"id":"1","quote":"no way"}]}\n```'
    picks = parse_rank_response(raw)
    candidates = [
        Candidate(0, 20, 1, 1, 1, 0.1, "first"),
        Candidate(40, 60, 2, 1, 1, 0.2, "second"),
    ]
    ranked = apply_ranking(candidates, picks)
    assert ranked[0].quote == "no way"
    assert ranked[0].start == 40
    assert {item.start for item in ranked} == {0, 40}


def test_green_bbox_and_bitrate():
    frame = np.zeros((10, 12, 3), dtype=np.uint8)
    frame[:, :] = (10, 250, 8)
    frame[3:7, 4:9] = (255, 255, 255)
    box = bbox_non_green(frame)
    assert box == (4, 3, 8, 6)
    crop = pad_even_crop(4, 3, 8, 6, 12, 10, pad=1)
    assert crop.w % 2 == 0 and crop.h % 2 == 0
    assert crop.x % 2 == 0
    rate = video_bitrate_for_limit(48 * 1024 * 1024, 30)
    assert 200_000 <= rate < int(48 * 1024 * 1024 * 8 / 30)
