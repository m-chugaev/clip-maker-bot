import pytest

from clipmaker.timeparse import (
    TimeRange,
    clamp_ranges,
    format_hms,
    format_ts,
    parse_crop_spec,
    parse_message,
    parse_timestamp,
    split_crop_args,
    split_request,
)


def test_timestamp_hms_and_ms():
    assert parse_timestamp("1:23:10") == 1 * 3600 + 23 * 60 + 10
    assert parse_timestamp("12:01") == 12 * 60 + 1
    assert parse_timestamp("0:10.5") == 10.5
    assert parse_timestamp("1:02:03.250") == 3600 + 120 + 3.25
    assert parse_timestamp("1:02:03,25") == 3600 + 120 + 3.25


def test_timestamp_rejects_bad_clock():
    with pytest.raises(ValueError):
        parse_timestamp("1:02:75")
    with pytest.raises(ValueError):
        parse_timestamp("1:75:00")
    with pytest.raises(ValueError):
        parse_timestamp("90")


def test_message_range_and_url():
    parsed = parse_message("https://www.twitch.tv/videos/2922492005?t=1h2m3s 1:23:10-1:24:00")
    assert parsed.vod_id == "2922492005"
    assert parsed.url == "https://www.twitch.tv/videos/2922492005"
    assert len(parsed.ranges) == 1
    assert parsed.ranges[0].start == 1 * 3600 + 23 * 60 + 10
    assert parsed.ranges[0].end == 1 * 3600 + 24 * 60


def test_multiple_ranges_dashes_and_order():
    text = "twitch.tv/videos/15 12:01-12:40 0:10.5–0:12.25 1:00:00—1:00:05"
    parsed = parse_message(text)
    assert parsed.vod_id == "15"
    assert [item.start for item in parsed.ranges] == [12 * 60 + 1, 10.5, 3600]
    assert parsed.ranges[1].end == 12.25
    assert parsed.ranges[2].end == 3605


def test_range_must_move_forward():
    with pytest.raises(ValueError):
        parse_message("1:00:10-1:00:10")
    with pytest.raises(ValueError):
        parse_message("0:20-0:10")


def test_followup_without_url():
    parsed = parse_message("1:02:00-1:02:08")
    assert parsed.url is None
    assert parsed.ranges[0].duration == 8


def test_overlay_and_nocam_flags():
    on = parse_message("https://twitch.tv/videos/9 1:00:00-1:00:10 +оверлей")
    assert on.overlay is True
    assert on.no_webcam is False
    off = parse_message("без оверлея 1:00:00-1:00:10")
    assert off.overlay is False
    cam = parse_message("без вебки 1:00:00-1:00:04")
    assert cam.no_webcam is True
    both = parse_message("+overlay -overlay 1:00:00-1:00:05")
    assert both.overlay is False


def test_bare_numbers_in_a_window_are_hours():
    plain = parse_message("8-13")
    marked = parse_message("8ч-13ч")
    upper = parse_message("8Ч-13Ч")
    assert plain.ranges[0] == TimeRange(8 * 3600, 13 * 3600)
    assert marked.ranges[0] == plain.ranges[0]
    assert upper.ranges[0] == plain.ranges[0]
    mixed = parse_message("8:30-13")
    assert mixed.ranges[0].start == 8 * 3600 + 30 * 60
    assert mixed.ranges[0].end == 13 * 3600
    clocks = parse_message("8:30-9:10")
    assert clocks.ranges[0] == TimeRange(8 * 60 + 30, 9 * 60 + 10)
    long_clip = parse_message("8:00:00-12:30:00")
    assert long_clip.ranges[0] == TimeRange(8 * 3600, 12 * 3600 + 30 * 60)


def test_long_window_clamps_and_short_range_stays_a_clip():
    vod = 10 * 3600 + 35 * 60
    clamped = clamp_ranges(parse_message("8-13").ranges, vod)
    assert clamped[0].start == 8 * 3600
    assert clamped[0].end == vod
    clips, windows = split_request(clamped, 180)
    assert clips == ()
    assert windows == clamped
    short = parse_message("1:00-1:30").ranges
    clips, windows = split_request(short, 180)
    assert windows == ()
    assert clips[0].duration == 30
    clips, windows = split_request((TimeRange(0, 180), TimeRange(200, 381)), 180)
    assert clips[0].duration == 180
    assert windows[0].duration == 181
    with pytest.raises(ValueError):
        clamp_ranges((TimeRange(12 * 3600, 13 * 3600),), 10 * 3600)


def test_format_helpers():
    assert format_ts(98) == "00:01:38.000"
    assert format_ts(110.25) == "00:01:50.250"
    assert format_hms(4990) == "1:23:10"
    assert format_hms(90) == "1:30"


def test_crop_forms():
    assert parse_crop_spec("0 314 397 223") == (0, 314, 397, 223)
    assert parse_crop_spec("x=0 y=314 w=397 h=223") == (0, 314, 397, 223)
    assert parse_crop_spec("x=0..397,y=314..537") == (0, 314, 397, 223)
    assert parse_crop_spec("0..397 314..537") == (0, 314, 397, 223)
    assert parse_crop_spec("0,266 400×222") == (0, 266, 400, 222)
    assert parse_crop_spec("0 266 400x222") == (0, 266, 400, 222)
    assert parse_crop_spec("0;266;400;222") == (0, 266, 400, 222)
    assert parse_crop_spec("0,266 400х222") == (0, 266, 400, 222)
    assert split_crop_args("realkatieb 0 314 397 223") == ("realkatieb", "0 314 397 223")
    assert split_crop_args("0 293 445 251") == (None, "0 293 445 251")
    with pytest.raises(ValueError):
        parse_crop_spec("только текст")
