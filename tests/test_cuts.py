import logging

import numpy as np

from clipmaker.edit import (
    AUDIO_FADE,
    MAX_EVENTS_10S,
    MAX_REMOVE_FRAC,
    MIN_EVENT_GAP,
    XFADE,
    XFADE_STEP,
    build_segments,
    expand_hook,
    plan_edit,
    plan_keeps,
)
from clipmaker.subs import Word


def _words(*pairs: tuple[float, float, str]) -> list[Word]:
    return [Word(start, end, token) for start, end, token in pairs]


def _covers(keeps: tuple[tuple[float, float], ...] | list[tuple[float, float]], moment: float) -> bool:
    return any(start <= moment <= end for start, end in keeps)


def _pcm(duration: float, spans: tuple[tuple[float, float, float], ...] = ()) -> np.ndarray:
    pcm = np.zeros(int(round(duration * 16000)), dtype=np.float32)
    for start, end, amp in spans:
        pcm[int(start * 16000) : int(end * 16000)] = amp
    return pcm


def _legacy_kept(words: list[Word], duration: float) -> float:
    speech: list[list[float]] = []
    for word in sorted(words, key=lambda item: (item.start, item.end)):
        start = min(duration, max(0.0, float(word.start)))
        end = min(duration, max(start, float(word.end)))
        if end - start < 0.02:
            continue
        if not speech or start - speech[-1][1] > 0.45:
            speech.append([start, end])
        else:
            speech[-1][1] = max(speech[-1][1], end)
    kept = 0.0
    previous = 0.0
    for index, (start, end) in enumerate(speech):
        if index + 1 < len(speech):
            tail = min(0.15, max(0.0, speech[index + 1][0] - end))
        else:
            tail = min(0.15, max(0.0, duration - end))
        begin = max(previous, start)
        stop = min(duration, end + tail)
        if stop > begin:
            kept += stop - begin
        previous = stop
    return kept


def test_loud_wordless_gap_stays_and_quiet_gap_is_cut():
    duration = 14.0
    words = _words((0.2, 0.8, "hello."), (8.0, 8.6, "wow."), (12.0, 12.8, "punchline."))
    loud = plan_keeps(words, duration, pcm=_pcm(duration, ((1.2, 7.4, 0.25),)))
    assert loud.loud >= 1
    assert _covers(loud.keeps, 4.0)
    quiet = plan_keeps(
        _words(
            (0.0, 0.4, "this"),
            (0.5, 1.0, "is"),
            (1.1, 1.8, "setup."),
            (6.0, 6.5, "then"),
            (6.6, 7.4, "middle."),
            (12.0, 12.8, "punchline."),
        ),
        duration,
    )
    assert quiet.cuts >= 1
    assert not _covers(quiet.keeps, 4.0)


def test_remove_cap_restores_the_shortest_pauses_first():
    duration = 30.0
    words = _words(
        (0.0, 1.5, "alpha."),
        (3.8, 5.3, "beta."),
        (7.6, 9.1, "gamma."),
        (18.4, 20.0, "delta."),
        (27.0, 28.5, "omega."),
    )
    report = plan_keeps(words, duration)
    assert report.removed / duration <= MAX_REMOVE_FRAC + 1e-6
    assert _covers(report.keeps, 3.0)
    assert _covers(report.keeps, 6.4)
    assert not _covers(report.keeps, 14.0)
    assert report.min_skip >= 2


def test_payoff_zone_keeps_the_pause_and_blocks_punch_zooms():
    words = _words((1.0, 1.6, "setup."), (8.0, 8.4, "you"), (8.5, 9.1, "did"), (9.2, 9.8, "it."))
    duration = 12.0
    report = plan_keeps(words, duration)
    assert report.punchline is not None and report.punchline[0] == 8.0
    assert report.payoff >= 1
    assert report.protect is not None
    assert _covers(report.keeps, 4.0)
    plan = plan_edit(words, duration)
    protect = report.protect
    phrase = report.punchline[0]
    for segment in plan.segments:
        if segment.kind != "story" or segment.face:
            continue
        if segment.end <= protect[0] + 0.05 or segment.start >= phrase - 0.05:
            continue
        assert segment.zoom == 1.0
    face = [segment for segment in plan.segments if segment.face]
    assert face
    assert face[0].start <= phrase - 2.0 / 60.0 + 0.04


def test_phrase_guard_keeps_a_gap_inside_the_sentence():
    words = _words((0.0, 0.4, "hello"), (1.6, 2.0, "there"), (2.2, 2.8, "friend."), (8.0, 8.8, "punchline."))
    report = plan_keeps(words, 10.0)
    assert report.phrase >= 1
    assert _covers(report.keeps, 1.0)


def test_min_skip_merges_a_removal_under_point_eight_seconds():
    words = _words((0.0, 0.5, "one."), (1.5, 2.0, "two."), (2.2, 3.5, "middle."), (8.0, 9.2, "punchline."))
    report = plan_keeps(words, 10.0)
    assert report.min_skip >= 1
    assert _covers(report.keeps, 1.0)


def test_hook_takes_the_whole_phrase():
    straddling = expand_hook((0.0, 3.0), _words((0.2, 0.5, "he"), (0.6, 0.9, "walked"), (2.8, 3.4, "inside.")), 10.0)
    assert straddling[0] <= 0.2
    assert straddling[1] >= 3.4 - 1e-3
    extended = expand_hook(
        (0.0, 3.0),
        _words((0.2, 0.5, "he"), (2.7, 3.1, "walked"), (3.2, 3.6, "inside"), (3.7, 4.1, "quietly.")),
        12.0,
    )
    assert extended[1] >= 4.1 - 1e-3


def test_jump_fades_follow_the_level_and_consecutive_takes_stay_short():
    duration = 16.0
    pcm = _pcm(duration, ((0.0, 4.0, 0.5), (10.0, 16.0, 0.001)))
    segments = build_segments((0.0, 3.0), [(0.0, 4.0), (10.0, 16.0)], pcm=pcm)
    story = [segment for segment in segments if segment.kind == "story"]
    jump = next(segment for segment in story if abs(segment.start - 10.0) < 1e-3)
    assert jump.fade == XFADE_STEP
    consecutive = [
        segment
        for previous, segment in zip(story, story[1:])
        if abs(segment.start - previous.end) <= 0.03
    ]
    assert consecutive
    assert all(segment.fade == AUDIO_FADE for segment in consecutive)
    plain = build_segments((0.0, 3.0), [(0.0, 4.0), (10.0, 16.0)])
    plain_jump = next(
        segment for segment in plain if segment.kind == "story" and abs(segment.start - 10.0) < 1e-3
    )
    assert plain_jump.fade == XFADE


def test_synthetic_45s_keeps_the_scream_and_logs_the_cut(caplog):
    duration = 45.0
    words = _words(
        (0.3, 0.7, "look"),
        (0.8, 1.2, "at"),
        (1.3, 1.8, "this."),
        (16.0, 16.4, "he"),
        (16.5, 17.1, "actually"),
        (17.2, 17.8, "did"),
        (17.9, 18.5, "that."),
        (27.0, 27.4, "then"),
        (27.5, 28.1, "everyone"),
        (28.2, 28.9, "screamed."),
        (40.0, 40.4, "that"),
        (40.5, 40.8, "is"),
        (40.9, 41.3, "the"),
        (41.4, 41.9, "whole"),
        (42.0, 42.7, "point."),
    )
    pcm = _pcm(duration, ((2.2, 15.4, 0.25),))
    report = plan_keeps(words, duration, pcm=pcm)
    assert _covers(report.keeps, 8.0)
    assert not _covers(report.keeps, 23.0)
    assert report.removed / duration <= MAX_REMOVE_FRAC + 1e-6
    assert report.loud >= 1
    legacy = _legacy_kept(words, duration)
    assert report.kept > legacy + 10.0
    plan = plan_edit(words, duration, pcm=pcm)
    events: list[float] = []
    cursor = 0.0
    previous = None
    for segment in plan.segments:
        if segment.kind == "story":
            changed = (
                previous is None
                or previous.kind != "story"
                or abs(segment.start - previous.end) > 0.04
                or abs(segment.zoom - previous.zoom) > 0.001
                or segment.face != previous.face
            )
            if changed:
                events.append(cursor)
            previous = segment
        cursor += segment.duration
    for left, right in zip(events, events[1:]):
        assert right - left >= MIN_EVENT_GAP - 0.03
    for moment in events:
        packed = [item for item in events if moment - 10.0 < item <= moment + 1e-6]
        assert len(packed) <= MAX_EVENTS_10S
    with caplog.at_level(logging.INFO):
        plan_edit(words, duration, pcm=pcm)
    assert "loud=" in caplog.text
    assert "phrase=" in caplog.text
    assert "payoff=" in caplog.text
    assert "min-skip=" in caplog.text
    assert f"source={duration:.3f}s" in caplog.text
