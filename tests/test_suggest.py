import json
from pathlib import Path

import pytest

from clipmaker.chat import chat_cache_path, load_chat, read_cached_chat, walk_chat, write_cached_chat
from clipmaker.clips import ViewerClip, clip_from_node, walk_clips
from clipmaker.moments import ChatMessage
from clipmaker.suggest import (
    SEGMENT_SECONDS,
    Moment,
    Signal,
    adjust_index,
    chat_progress,
    format_moments,
    gather_moments,
    is_caps,
    is_hot,
    moment_buttons,
    moment_reason,
    parse_adjust,
    read_segment_cache,
    segment_cache_path,
    segment_spans,
    shift_moment,
    suggest_moments,
    twitch_link,
    write_segment_cache,
)


def quiet(duration: int) -> list[ChatMessage]:
    return [ChatMessage(stamp, "u", "hi") for stamp in range(0, duration, 10)]


def burst(duration: int, at: int, count: int, text: str) -> list[ChatMessage]:
    messages = [item for item in quiet(duration) if item.t // 10 != at // 10]
    messages.extend(ChatMessage(at, "u", text) for _ in range(count))
    return messages


def test_hot_tokens_and_caps():
    assert is_hot("KEKW")
    assert is_hot("that was LUL")
    assert is_hot("OMEGALUL")
    assert is_hot("LMAO")
    assert is_hot("ахахах")
    assert is_hot("wait!!!")
    assert not is_hot("hello")
    assert is_caps("THIS IS LOUD")
    assert not is_caps("Hello there")
    assert not is_caps("LOL")


def test_flat_chat_has_no_moments():
    assert suggest_moments([], quiet(600), 600) == []


def test_chat_spike_starts_before_the_peak():
    messages = burst(600, 300, 20, "KEKW ахах !!!")
    moments = suggest_moments([], messages, 600)
    assert len(moments) == 1
    moment = moments[0]
    assert 290 <= moment.start <= 296
    assert moment.end >= 310
    assert 30 <= moment.duration <= 60
    assert moment.chat_ratio >= 5
    reason = moment_reason(moment)
    assert reason.startswith("🔥 чат ×")
    body = format_moments("2922492005", moments, 0)
    assert "00:04:52" in body
    assert twitch_link("2922492005", moment.start) in body
    assert "?t=4m52s" in body


def test_nearby_spikes_merge_and_distant_ones_stay():
    messages = burst(800, 100, 16, "LUL")
    messages = [item for item in messages if item.t // 10 != 12]
    messages.extend(ChatMessage(120, "u", "LMAO") for _ in range(16))
    messages = [item for item in messages if item.t // 10 != 40]
    messages.extend(ChatMessage(400, "u", "KEKW") for _ in range(16))
    moments = suggest_moments([], messages, 800)
    assert len(moments) == 2
    early = [item for item in moments if item.start < 200]
    late = [item for item in moments if item.end > 380]
    assert len(early) == 1
    assert len(late) == 1
    assert early[0].end >= 130
    assert early[0].start <= 100


def test_laugh_and_caps_rank_above_the_same_sized_plain_spike():
    messages = burst(800, 100, 12, "hello")
    messages = [item for item in messages if item.t // 10 != 50]
    messages.extend(ChatMessage(500, "u", "KEKW АХАХ !!! THIS IS INSANE") for _ in range(12))
    moments = suggest_moments([], messages, 800)
    assert len(moments) == 2
    assert moments[0].start > 400
    assert moments[0].score > moments[1].score


def test_overlapping_viewer_clips_merge_and_rank_by_views():
    clips = [
        ViewerClip(100, 30, 10),
        ViewerClip(110, 30, 40),
        ViewerClip(500, 20, 100),
        ViewerClip(5000, 30, 999),
    ]
    moments = suggest_moments(clips, [], 1000)
    assert len(moments) == 2
    assert moments[0].clip_count == 1
    assert moments[0].start <= 500 <= moments[0].end
    merged = moments[1]
    assert merged.clip_count == 2
    assert merged.start <= 110 <= merged.end
    assert 30 <= merged.duration <= 60
    assert "📎 2 клипа зрителей" in moment_reason(merged)
    assert "📎 1 клип зрителей" in moment_reason(moments[0])


def test_clip_and_chat_windows_merge_reasons():
    clips = [ViewerClip(200, 30, 40)]
    messages = burst(800, 210, 20, "OMEGALUL")
    moments = suggest_moments(clips, messages, 800)
    assert len(moments) == 1
    reason = moment_reason(moments[0])
    assert "📎 1 клип зрителей" in reason
    assert "🔥 чат ×" in reason


def test_audio_signal_can_join_later():
    clips = [ViewerClip(200, 30, 15)]
    extra = [Signal("audio", 190, 240, 3.0, audio=4.0)]
    moments = suggest_moments(clips, [], 800, extra=extra)
    assert len(moments) == 1
    assert moments[0].clip_count == 1
    assert moments[0].audio == 4
    assert "🔊 звук" in moment_reason(moments[0])


def test_pages_links_and_toggle_buttons():
    clips = [ViewerClip(index * 120, 20, 80 - index) for index in range(12)]
    moments = suggest_moments(clips, [], 20000)
    assert len(moments) == 12
    first = format_moments("42", moments, 0, {1})
    assert first.count("https://www.twitch.tv/videos/42?t=") == 10
    assert first.startswith("✅ 2.") is False
    assert "\n✅ 2. " in f"\n{first}"
    second = format_moments("42", moments, 1)
    assert second.count("https://") == 2
    rows = moment_buttons(len(moments), 0, {1})
    assert rows[0][1] == ("✅ 2", "mom:1")
    assert rows[-1] == [("Сделать выбранные", "mom:go"), ("Ещё 10", "mom:more")]
    later = moment_buttons(len(moments), 1, set())
    assert ("Назад", "mom:back") in later[-1]
    assert later[0][0][1] == "mom:10"


def test_adjust_shifts_start_and_end_without_eating_ranges():
    assert parse_adjust("3 -10 +20") == (3, -10, 20)
    assert parse_adjust("3 -10") == (3, -10, 0)
    assert parse_adjust("3 +20") == (3, 0, 20)
    assert parse_adjust("1:02:00-1:03:00") is None
    assert parse_adjust("0 314 397 223") is None
    moment = suggest_moments([ViewerClip(100, 20, 10)], [], 500)[0]
    shifted = shift_moment(moment, -10, 20, 500)
    assert shifted.start == moment.start - 10
    assert shifted.end == moment.end + 20
    assert shifted.clip_count == moment.clip_count
    clamped = shift_moment(moment, -1000, 1000, 120, max_len=50)
    assert clamped.start >= 0
    assert clamped.end <= 120
    assert clamped.duration <= 50
    assert adjust_index(3, 1, 25) == 12
    assert adjust_index(11, 0, 25) is None


def test_clip_fixture_pages_follow_the_cursor():
    payload = json.loads(
        """
        {
          "pages": [
            {
              "edges": [
                {"cursor": null, "node": {"viewCount": 4, "durationSeconds": 30, "videoOffsetSeconds": 330}},
                {"cursor": "cursor-1", "node": {"viewCount": 19, "durationSeconds": 30, "videoOffsetSeconds": 488}}
              ],
              "pageInfo": {"hasNextPage": true}
            },
            {
              "edges": [
                {"cursor": "cursor-2", "node": {"viewCount": 8, "durationSeconds": 15, "videoOffsetSeconds": 1086}},
                {"cursor": "cursor-2", "node": {"viewCount": 1, "durationSeconds": null, "videoOffsetSeconds": null}}
              ],
              "pageInfo": {"hasNextPage": false}
            }
          ]
        }
        """
    )
    seen: list[str | None] = []

    def fetch(cursor: str | None) -> dict:
        seen.append(cursor)
        if cursor is None:
            return payload["pages"][0]
        assert cursor == "cursor-1"
        return payload["pages"][1]

    clips = walk_clips(fetch)
    assert seen == [None, "cursor-1"]
    assert [(item.offset, item.views) for item in clips] == [(330, 4), (488, 19), (1086, 8)]
    assert clip_from_node({"videoOffsetSeconds": None}) is None


def test_chat_fixture_roundtrip_and_cache(tmp_path: Path):
    raw = {
        "video_id": "2922492005",
        "messages": [
            {"t": 12, "user": "neo", "text": "KEKW"},
            {"t": 40, "user": "a", "text": "ахах!!!"},
        ],
    }
    path = chat_cache_path(tmp_path, "2922492005")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    loaded = read_cached_chat(path)
    assert loaded == [ChatMessage(12, "neo", "KEKW"), ChatMessage(40, "a", "ахах!!!")]
    write_cached_chat(path, "2922492005", loaded or [])
    again = json.loads(path.read_text(encoding="utf-8"))
    assert again["messages"][0]["text"] == "KEKW"
    assert chat_cache_path(tmp_path, "../etc").name == "chat.json"


def test_load_chat_skips_the_network_when_cached(tmp_path, monkeypatch):
    write_cached_chat(chat_cache_path(tmp_path, "7"), "7", [ChatMessage(3, "u", "LUL")])

    def boom(*_args, **_kwargs):
        raise AssertionError("network")

    monkeypatch.setattr("clipmaker.chat.download_chat", boom)
    assert load_chat("7", 90, tmp_path)[0].text == "LUL"


def test_hour_segments_cover_a_long_vod_and_a_search_window():
    spans = segment_spans(10 * 3600 + 35 * 60)
    assert spans[0] == (0, SEGMENT_SECONDS)
    assert spans[-1] == (10 * 3600, 10 * 3600 + 35 * 60)
    assert all(end - start <= SEGMENT_SECONDS for start, end in spans)
    window = segment_spans(10 * 3600 + 35 * 60, [(8 * 3600, 12 * 3600 + 30 * 60)])
    assert window[0][0] == 8 * 3600
    assert window[-1][1] == 10 * 3600 + 35 * 60
    assert all(start >= 8 * 3600 for start, _end in window)
    assert segment_spans(7200, [(3600, 5000), (4800, 7000)]) == [(3600, 7000)]


def test_segments_score_locally_and_keep_only_candidates():
    messages = burst(7200, 100, 16, "KEKW")
    calls: list[tuple[float, float]] = []

    def fetch(start: float, end: float) -> list[ChatMessage]:
        calls.append((start, end))
        assert end - start <= SEGMENT_SECONDS
        return [item for item in messages if start <= item.t < end]

    found = gather_moments(7200, segment_spans(7200), [], fetch)
    assert calls == [(0, 3600), (3600, 7200)]
    assert len(found) == 1
    assert found[0].start < 3600
    direct = suggest_moments([], [item for item in messages if item.t < 3600], 3600)
    assert found[0].chat_ratio == pytest.approx(direct[0].chat_ratio)


def test_each_segment_keeps_its_best_candidate_for_the_global_list():
    clips = [
        ViewerClip(100, 20, 10),
        ViewerClip(500, 20, 80),
        ViewerClip(4000, 20, 40),
    ]
    found = gather_moments(7200, [(0, 3600), (3600, 7200)], clips, lambda _start, _end: [], keep=1)
    assert len(found) == 2
    assert found[0].start <= 500 <= found[0].end
    assert any(item.start > 3600 for item in found)
    assert all(item.clip_count == 1 for item in found)


def test_chat_progress_and_segment_cache(tmp_path: Path):
    assert chat_progress(4 * 3600 + 12 * 60, 10 * 3600 + 35 * 60) == "4:12:00 / 10:35:00"
    assert chat_progress(4 * 3600 + 12 * 60, 10 * 3600 + 35 * 60, 5, 11) == "5/11 · 4:12:00 / 10:35:00"
    stored = [Moment(120.0, 165.0, 3.5, clip_count=2, chat_ratio=4.0)]
    path = segment_cache_path(tmp_path, "2924282282", 0, 3600)
    write_segment_cache(path, "2924282282", 0, 3600, stored)
    assert read_segment_cache(path, "2924282282", 0, 3600) == stored
    assert path.name == "seg-0-3600.json"
    hits: list[tuple[float, float]] = []

    def fetch(start: float, end: float) -> list[ChatMessage]:
        hits.append((start, end))
        return burst(3600, 100, 16, "LUL")

    def cache_get(start: float, end: float):
        return read_segment_cache(segment_cache_path(tmp_path, "7", start, end), "7", start, end)

    def cache_put(start: float, end: float, moments):
        write_segment_cache(segment_cache_path(tmp_path, "7", start, end), "7", start, end, moments)

    first = gather_moments(3600, [(0, 3600)], [], fetch, cache_get=cache_get, cache_put=cache_put)
    assert hits == [(0, 3600)]
    second = gather_moments(3600, [(0, 3600)], [], fetch, cache_get=cache_get, cache_put=cache_put)
    assert hits == [(0, 3600)]
    assert second == first


def test_walk_chat_reports_offsets():
    offsets: list[int] = []

    def fetch(offset: int) -> list[dict]:
        if offset > 20:
            return []
        return [
            {
                "node": {
                    "id": f"c{offset}",
                    "contentOffsetSeconds": offset,
                    "commenter": {"displayName": "u"},
                    "message": {"body": "hi"},
                }
            }
        ]

    messages = walk_chat(fetch, 0, 25, max_pages=10, on_offset=offsets.append)
    assert messages
    assert offsets[0] == 0
    assert offsets[-1] >= offsets[0]
