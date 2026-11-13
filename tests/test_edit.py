import numpy as np

from clipmaker.edit import (
    MAX_EVENTS_10S,
    MIN_EVENT_GAP,
    accepts_title,
    best_title,
    build_description,
    build_segments,
    build_tags,
    cut_pauses,
    drop_silent,
    energy_track,
    fit_length,
    hook_title,
    loudnorm_filter,
    normalize_title,
    parse_hook_offset,
    parse_loudnorm,
    pick_hook,
    plan_edit,
    score_title,
    snap_words,
    trim_clause,
)
from clipmaker.subs import Word, censor_word, split_lines


def _words(*pairs: tuple[float, float, str]) -> list[Word]:
    return [Word(start, end, token) for start, end, token in pairs]


def test_long_pauses_are_cut_and_short_ones_stay():
    words = _words((0.0, 0.3, "hi"), (0.5, 0.7, "there"), (2.2, 2.4, "boom"))
    keeps = cut_pauses(words, 8.0)
    # "there" does not end the sentence and "boom" comes back inside 1.5s, so that gap stays.
    assert any(start <= 0.4 and end >= 2.4 for start, end in keeps)
    quiet = cut_pauses([], 8.0)
    assert quiet == [(0.0, 8.0)]
    long_quiet = cut_pauses([], 70.0)
    assert long_quiet[0][1] - long_quiet[0][0] <= 50.0
    assert long_quiet[0][1] == 70.0
    longer = cut_pauses([], 100.0)
    assert longer[0][1] == 100.0
    assert longer[0][1] - longer[0][0] >= 65.0 - 0.05


def test_short_story_is_not_stretched_and_long_story_keeps_the_ending():
    short = fit_length([(0.0, 8.0)], hook_len=3.0)
    assert short == [(0.0, 8.0)]
    long = fit_length([(0.0, 20.0), (30.0, 50.0), (60.0, 90.0)], hook_len=3.0)
    assert long[-1][1] == 90.0
    assert sum(end - start for start, end in long) <= 50.0 - 3.0


def test_subtitle_lines_and_profanity_mask():
    lines = split_lines(["he", "walked", "into", "the", "fire"])
    assert [word for line in lines for word in line] == ["he", "walked", "into", "the", "fire"]
    assert all(1 <= len(line) <= 3 for line in lines)
    assert all(line[-1] not in {"the", "a", "of"} for line in lines)
    assert censor_word("fuck!") == "***!"
    assert censor_word("class") == "class"
    assert censor_word("Fuck-Ass!") == "***-***!"


def test_hook_title_does_not_repeat_the_opening():
    words = _words(
        (0.0, 0.2, "hello"),
        (0.2, 0.4, "there"),
        (0.4, 0.6, "friend"),
        (1.2, 1.4, "he"),
        (1.4, 1.6, "walked"),
        (1.6, 1.8, "into"),
        (1.8, 2.0, "the"),
        (2.0, 2.2, "fire"),
    )
    title = hook_title(words)
    assert title == "HE WALKED INTO THE FIRE"
    assert title.casefold() != "hello there friend"
    assert normalize_title("he walked home") == "HE WALKED HOME"
    assert normalize_title("he <walked> home") == "HE WALKED HOME"
    assert normalize_title("no") is None
    assert normalize_title("road rage I") is None
    assert normalize_title("he walked in") is None
    assert parse_hook_offset("0:03", 10) == 3
    assert parse_hook_offset("12", 10) is None


def test_punch_schedule_is_uneven_and_ends_on_the_face():
    segments = build_segments((4.0, 7.0), [(0.0, 30.0)])
    assert segments[0].kind == "hook" and segments[0].fade_in is False and segments[0].zoom == 1.12
    assert segments[1].kind == "flash"
    story = [segment for segment in segments if segment.kind == "story"]
    assert story[-1].face and story[-1].zoom == 1.65
    full = [segment for segment in story if not segment.face]
    assert full
    assert all(1.10 <= segment.zoom <= 1.12 for segment in full)
    events: list[float] = []
    cursor = 0.0
    previous = None
    for segment in segments:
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
    assert len({round(segment.zoom, 2) for segment in full}) >= 2
    total = sum(segment.duration for segment in segments)
    face_at = sum(segment.duration for segment in segments if not segment.face)
    # The face window is the tail. A slice that started just before it can be absorbed.
    assert total - face_at >= 6.0
    jumped = build_segments((0.0, 3.0), [(0.0, 4.0), (10.0, 16.0)])
    assert any(abs(segment.start - 10.0) < 1e-6 for segment in jumped if segment.kind == "story")
    plan = plan_edit(_words((0.2, 0.4, "go"), (0.5, 0.7, "now"), (0.8, 1.0, "please")), 10)
    assert plan.duration < 25
    assert pick_hook([], 10) == (7.0, 10.0)


def test_fallback_title_trims_to_a_whole_clause():
    road = _words(
        (0.0, 0.2, "hello"),
        (0.2, 0.4, "there"),
        (1.2, 1.4, "might"),
        (1.4, 1.6, "have"),
        (1.6, 1.8, "a"),
        (1.8, 2.0, "problem"),
        (2.0, 2.2, "with"),
        (2.2, 2.4, "road"),
        (2.4, 2.6, "rage"),
        (2.6, 2.8, "I"),
    )
    assert hook_title(road) == "PROBLEM WITH ROAD RAGE"
    fault = _words(
        (0.0, 0.2, "hello"),
        (0.2, 0.4, "there"),
        (1.2, 1.4, "okay,"),
        (1.4, 1.6, "this"),
        (1.6, 1.8, "is"),
        (1.8, 2.0, "not"),
        (2.0, 2.2, "my"),
        (2.2, 2.4, "fault"),
        (2.4, 2.6, "at"),
        (2.6, 2.8, "this"),
    )
    assert hook_title(fault) == "THIS IS NOT MY FAULT"
    assert trim_clause(["um", "he", "walked", "into", "the"]) == ["he", "walked"]
    assert accepts_title("MIGHT HAVE A PROBLEM WITH ROAD RAGE I", road) is None
    assert accepts_title("ROAD RAGE I", road) is None
    assert normalize_title("might have a problem with everything") == "MIGHT HAVE A PROBLEM WITH EVERYTHING"
    assert accepts_title("MIGHT HAVE A PROBLEM WITH EVERYTHING", road) is None
    assert accepts_title("OKAY, THIS IS NOT MY FAULT AT THIS", fault) is None
    assert accepts_title("HE WALKED INTO THE FIRE", road) == "HE WALKED INTO THE FIRE"
    assert accepts_title("SOMETHING WENT WRONG AT", road) is None
    fresh = best_title(
        [
            "MIGHT HAVE A PROBLEM WITH ROAD RAGE I",
            "HE WALKED INTO THE FIRE",
            "LOST IT IN 3 SECONDS",
        ],
        road,
    )
    assert fresh == "LOST IT IN 3 SECONDS"
    assert score_title("LOST IT IN 3 SECONDS") > score_title("HE WALKED INTO THE FIRE")


def test_hook_lands_on_the_loud_peak():
    words = [Word(index * 0.14, index * 0.14 + 0.12, "talk") for index in range(20)]
    words.append(Word(7.0, 7.2, "no"))
    energy = [(index * 0.25, 0.02) for index in range(40)]
    energy = [(moment, 1.0 if abs(moment - 7.0) < 1e-6 else level) for moment, level in energy]
    start, end = pick_hook(words, 10.0, energy=energy)
    assert start <= 7.0 <= end
    assert start >= 4.0
    quiet, _quiet_end = pick_hook(words, 10.0)
    assert quiet < 1.0
    pcm = np.zeros(16000, dtype=np.float32)
    pcm[8000:8400] = 0.8
    track = energy_track(pcm, 16000, 0.25)
    assert max(track, key=lambda item: item[1])[0] == 0.5


def test_silence_hallucinations_drop_and_cuts_snap():
    words = _words((0.0, 0.4, "real"), (1.0, 1.3, "ghost"))
    assert [word.word for word in drop_silent(words, [0.08, 0.001])] == ["real"]
    snapped = snap_words(_words((1.02, 1.4, "hi")), [1.0, 3.0])
    assert snapped[0].start == 1.0


def test_description_matches_the_template_and_has_no_brackets():
    text = build_description(
        channel="<Kai>",
        vod_id="2924282282",
        start=32 * 3600 + 16 * 60 + 2,
        stream_title="PLAYING <GTA>",
    )
    assert "<" not in text and ">" not in text
    assert text.startswith("Clip from Kai\n")
    assert "Twitch: https://www.twitch.tv/kai\n" in text
    assert "Stream: PLAYING GTA\n" in text
    assert "VOD: https://www.twitch.tv/videos/2924282282?t=32h16m2s\n" in text
    assert "All credit goes to Kai. Clip edited by Chat Explodes." in text
    assert "If you're the creator and want this removed, contact me and I'll take it down." in text
    assert "🔔 Subscribe for the funniest Twitch moments: @ChatExplodesMoments" in text
    assert "#shorts #Twitch #Kai #TwitchClips" in text
    assert "TAGS\n" in text
    assert all("<" not in tag and ">" not in tag for tag in build_tags("<Kai>"))
    measured = parse_loudnorm(
        '{ "input_i" : "-9.23", "input_tp" : "0.54", "input_lra" : "14.00", '
        '"input_thresh" : "-20.73", "target_offset" : "-0.87" }'
    )
    assert measured is not None
    filt = loudnorm_filter(measured)
    assert "measured_I=-9.23" in filt
    assert "linear=true" in filt
    assert loudnorm_filter(None) == "loudnorm=I=-14:TP=-1:LRA=11"
