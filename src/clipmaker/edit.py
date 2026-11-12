from __future__ import annotations

import json
from dataclasses import dataclass, replace

import numpy as np

from clipmaker.subs import Word, censor_word, clean_word

HOOK_SECONDS = 3.0
FLASH_SECONDS = 5 / 60
PAUSE_THRESHOLD = 0.45
PAUSE_KEEP = 0.15
AUDIO_FADE = 0.010
END_ZOOM = 1.65
END_CARD_SECONDS = 6.2
MAX_OUTPUT_SECONDS = 50.0
PUNCH_GAPS = (2.4, 3.6, 2.7, 3.3, 2.2, 3.8, 2.9, 3.4)
PUNCH_ZOOMS = (1.12, 1.10, 1.12, 1.11, 1.10)
_TITLE_STOP = {"the", "a", "an", "of"}


@dataclass(frozen=True)
class Segment:
    kind: str
    start: float
    end: float
    zoom: float
    face: bool
    fade_in: bool

    @property
    def duration(self) -> float:
        if self.kind == "flash":
            return FLASH_SECONDS
        return max(0.0, self.end - self.start)


@dataclass(frozen=True)
class EditPlan:
    hook: tuple[float, float]
    title: str
    keeps: tuple[tuple[float, float], ...]
    segments: tuple[Segment, ...]

    @property
    def duration(self) -> float:
        return sum(segment.duration for segment in self.segments)


def cut_pauses(
    words: list[Word],
    duration: float,
    threshold: float = PAUSE_THRESHOLD,
    keep: float = PAUSE_KEEP,
) -> list[tuple[float, float]]:
    duration = max(0.0, float(duration))
    if duration <= 0:
        return []
    speech: list[list[float]] = []
    for word in sorted(words, key=lambda item: (item.start, item.end)):
        start = min(duration, max(0.0, float(word.start)))
        end = min(duration, max(start, float(word.end)))
        if end - start < 0.02:
            continue
        if not speech or start - speech[-1][1] > threshold:
            speech.append([start, end])
        else:
            speech[-1][1] = max(speech[-1][1], end)
    if not speech:
        if duration <= MAX_OUTPUT_SECONDS:
            return [(0.0, duration)]
        return [(duration - MAX_OUTPUT_SECONDS, duration)]
    keeps: list[tuple[float, float]] = []
    for index, (start, end) in enumerate(speech):
        if index + 1 < len(speech):
            gap = speech[index + 1][0] - end
            tail = min(keep, max(0.0, gap))
        else:
            tail = min(keep, max(0.0, duration - end))
        stop = min(duration, end + tail)
        begin = start
        if keeps and begin < keeps[-1][1]:
            begin = keeps[-1][1]
        if stop - begin > 0.04:
            keeps.append((begin, stop))
    return keeps


def fit_length(
    keeps: list[tuple[float, float]],
    *,
    hook_len: float,
    flash: float = FLASH_SECONDS,
    cap: float = MAX_OUTPUT_SECONDS,
) -> list[tuple[float, float]]:
    rows = [(float(start), float(end)) for start, end in keeps if end - start > 0.04]
    budget = cap - max(0.0, hook_len) - flash
    if budget <= 0.05:
        if not rows:
            return []
        start, end = rows[-1]
        return [(max(start, end - max(budget, 0.05)), end)]
    if sum(end - start for start, end in rows) <= budget + 1e-3:
        return rows
    kept = list(rows)
    while len(kept) > 1 and sum(end - start for start, end in kept) > budget + 1e-3:
        kept.pop(0)
    start, end = kept[0]
    overflow = sum(item_end - item_start for item_start, item_end in kept) - budget
    if overflow > 0.02:
        kept[0] = (min(end - 0.05, start + overflow), end)
    return [(item_start, item_end) for item_start, item_end in kept if item_end - item_start > 0.04]


def pick_hook(words: list[Word], duration: float, window: float = HOOK_SECONDS) -> tuple[float, float]:
    duration = max(0.0, float(duration))
    if duration <= window:
        return (0.0, duration)
    if not words:
        start = max(0.0, duration - window)
        return (start, start + window)
    best_start = 0.0
    best_score = -1.0
    start = 0.0
    while start <= duration - window + 1e-6:
        score = start / duration
        for word in words:
            mid = (word.start + word.end) / 2
            if start <= mid <= start + window:
                score += 1.0
                if any(mark in word.word for mark in "!?"):
                    score += 2.0
                token = clean_word(word.word)
                if token and censor_word(token) != token:
                    score += 1.5
        if score > best_score:
            best_score = score
            best_start = start
        start += 0.25
    return (best_start, min(duration, best_start + window))


def _phrases(words: list[Word]) -> list[list[str]]:
    groups: list[list[str]] = []
    current: list[str] = []
    last_end: float | None = None
    for word in sorted(words, key=lambda item: (item.start, item.end)):
        token = censor_word(clean_word(word.word)).strip()
        if not token:
            continue
        if current and last_end is not None and word.start - last_end > PAUSE_THRESHOLD:
            groups.append(current)
            current = []
        current.append(token)
        last_end = word.end
    if current:
        groups.append(current)
    return groups


def _title_from(tokens: list[str]) -> str:
    chosen = list(tokens[:8])
    while len(chosen) > 3 and chosen[-1].strip(".,!?").casefold() in _TITLE_STOP:
        chosen.pop()
    if len(chosen) < 3:
        return "WHAT JUST HAPPENED"
    return " ".join(chosen).upper().replace("<", "").replace(">", "")


def hook_title(words: list[Word]) -> str:
    phrases = _phrases(words)
    if not phrases:
        return "WHAT JUST HAPPENED"
    first = " ".join(phrases[0]).casefold()
    for phrase in phrases[1:]:
        if " ".join(phrase).casefold() == first or len(phrase) < 3:
            continue
        title = _title_from(phrase)
        if title.casefold() != first:
            return title
    flat = [token for phrase in phrases for token in phrase]
    tail = flat[max(1, len(flat) // 2) :]
    if len(tail) >= 3 and " ".join(tail[:8]).casefold() != first:
        return _title_from(tail)
    if len(flat) >= 6 and " ".join(flat[3:9]).casefold() != first:
        return _title_from(flat[3:9])
    return "WHAT JUST HAPPENED"


def normalize_title(text: str) -> str | None:
    parts = (text or "").replace("<", " ").replace(">", " ").split()
    if not 3 <= len(parts) <= 8:
        return None
    return " ".join(parts).upper()


def parse_hook_offset(text: str, duration: float) -> float | None:
    raw = (text or "").strip().replace(",", ".")
    if not raw:
        return None
    if ":" in raw:
        pieces = raw.split(":")
        try:
            numbers = [float(piece) for piece in pieces]
        except ValueError:
            return None
        if len(numbers) == 2:
            value = numbers[0] * 60 + numbers[1]
        elif len(numbers) == 3:
            value = numbers[0] * 3600 + numbers[1] * 60 + numbers[2]
        else:
            return None
    else:
        try:
            value = float(raw)
        except ValueError:
            return None
    if value < 0 or value >= max(duration, 0.01):
        return None
    return value


def _story_slices(keeps: list[tuple[float, float]]) -> list[Segment]:
    slices: list[Segment] = []
    for start, end in keeps:
        cursor = start
        while cursor < end - 0.04:
            gap = PUNCH_GAPS[len(slices) % len(PUNCH_GAPS)]
            zoom = PUNCH_ZOOMS[len(slices) % len(PUNCH_ZOOMS)]
            take = min(gap, end - cursor)
            if end - (cursor + take) < 0.35:
                take = end - cursor
            slices.append(Segment("story", cursor, cursor + take, zoom, False, True))
            cursor += take
    return slices


def _apply_face(segments: list[Segment]) -> list[Segment]:
    full = sum(segment.duration for segment in segments)
    face_at = max(0.0, full - END_CARD_SECONDS)
    output: list[Segment] = []
    cursor = 0.0
    for segment in segments:
        dur = segment.duration
        nxt = cursor + dur
        if segment.kind != "story" or nxt <= face_at + 1e-4:
            output.append(segment)
        elif cursor >= face_at - 1e-4:
            output.append(replace(segment, zoom=END_ZOOM, face=True))
        else:
            head = face_at - cursor
            if head < 0.08 or dur - head < 0.08:
                output.append(replace(segment, zoom=END_ZOOM, face=True))
            else:
                split_at = segment.start + head
                output.append(Segment(segment.kind, segment.start, split_at, segment.zoom, False, segment.fade_in))
                output.append(Segment(segment.kind, split_at, segment.end, END_ZOOM, True, True))
        cursor = nxt
    return output


def build_segments(hook: tuple[float, float], keeps: list[tuple[float, float]]) -> list[Segment]:
    start, end = hook
    if end - start < 0.04:
        end = start + min(HOOK_SECONDS, 0.4)
    segments = [Segment("hook", start, end, 1.12, False, False)]
    segments.append(Segment("flash", 0.0, FLASH_SECONDS, 1.0, False, False))
    segments.extend(_story_slices(keeps))
    return _apply_face(segments)


def plan_edit(words: list[Word], duration: float) -> EditPlan:
    duration = max(0.0, float(duration))
    hook = pick_hook(words, duration)
    keeps = fit_length(cut_pauses(words, duration), hook_len=hook[1] - hook[0])
    if not keeps and duration > 0:
        keeps = [(max(0.0, duration - min(duration, 3.0)), duration)]
    return EditPlan(
        hook=hook,
        title=hook_title(words),
        keeps=tuple(keeps),
        segments=tuple(build_segments(hook, keeps)),
    )


def with_title(plan: EditPlan, title: str) -> EditPlan:
    return replace(plan, title=title)


def with_hook(plan: EditPlan, start: float, duration: float) -> EditPlan:
    window = min(HOOK_SECONDS, max(0.0, duration - start))
    if window < 0.2:
        window = min(HOOK_SECONDS, max(duration, 0.2))
        start = max(0.0, duration - window)
    hook = (start, start + window)
    return replace(plan, hook=hook, segments=tuple(build_segments(hook, list(plan.keeps))))


def shift_segments(segments: list[Segment] | tuple[Segment, ...], offset: float) -> list[Segment]:
    if abs(offset) < 1e-6:
        return list(segments)
    shifted: list[Segment] = []
    for segment in segments:
        if segment.kind == "flash":
            shifted.append(segment)
            continue
        shifted.append(replace(segment, start=segment.start + offset, end=segment.end + offset))
    return shifted


def output_boundaries(segments: list[Segment] | tuple[Segment, ...]) -> list[float]:
    edges: list[float] = []
    cursor = 0.0
    for segment in segments:
        cursor += segment.duration
        edges.append(cursor)
    return edges


def map_words(words: list[Word], segments: list[Segment] | tuple[Segment, ...]) -> list[Word]:
    mapped: list[Word] = []
    cursor = 0.0
    ordered = sorted(words, key=lambda word: (word.start, word.end))
    for segment in segments:
        if segment.kind != "flash":
            for word in ordered:
                start = max(word.start, segment.start)
                end = min(word.end, segment.end)
                if end - start >= 0.02:
                    mapped.append(
                        Word(
                            cursor + (start - segment.start),
                            cursor + (end - segment.start),
                            word.word,
                        )
                    )
        cursor += segment.duration
    mapped.sort(key=lambda word: (word.start, word.end))
    return mapped


def skipped_spans(words: list[Word], duration: float, minimum: float = 0.8) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    cursor = 0.0
    for word in sorted(words, key=lambda item: item.start):
        if word.start - cursor >= minimum:
            spans.append((cursor, word.start))
        cursor = max(cursor, word.end)
    if duration - cursor >= minimum:
        spans.append((cursor, duration))
    return spans


def merge_words(base: list[Word], extra: list[Word]) -> list[Word]:
    merged = list(base)
    for word in extra:
        overlap = any(not (word.end <= old.start or word.start >= old.end) for old in merged)
        if overlap:
            continue
        merged.append(word)
    merged.sort(key=lambda item: (item.start, item.end))
    return merged


def levels_for(pcm: np.ndarray, words: list[Word], sample_rate: int = 16000) -> list[float]:
    levels: list[float] = []
    for word in words:
        start = max(0, int(float(word.start) * sample_rate))
        end = max(start + 1, int(float(word.end) * sample_rate))
        chunk = pcm[start:end]
        if chunk.size == 0:
            levels.append(0.0)
            continue
        samples = chunk.astype(np.float64)
        levels.append(float(np.sqrt(np.mean(np.square(samples)))))
    return levels


def drop_silent(words: list[Word], levels: list[float], ratio: float = 0.18, absolute: float = 0.008) -> list[Word]:
    if len(words) <= 1 or len(levels) != len(words):
        return list(words)
    positive = sorted(level for level in levels if level > 0)
    if not positive:
        return []
    median = positive[len(positive) // 2]
    floor = max(absolute, median * ratio)
    return [word for word, level in zip(words, levels) if level >= floor]


def snap_words(words: list[Word], boundaries: list[float], slack: float = 0.04) -> list[Word]:
    snapped: list[Word] = []
    for word in words:
        start = float(word.start)
        end = float(word.end)
        for edge in boundaries:
            if abs(start - edge) <= slack:
                start = edge
            if abs(end - edge) <= slack:
                end = edge
        if end < start:
            end = start
        if end - start < 0.04:
            end = start + 0.04
        snapped.append(Word(start, end, word.word))
    return snapped


def approval_text(plan: EditPlan) -> str:
    from clipmaker.timeparse import format_hms

    return f"Хук {format_hms(plan.hook[0])}–{format_hms(plan.hook[1])} 🎬\nНазвание: {plan.title} ✏️"


def _plain(value: str) -> str:
    return " ".join((value or "").replace("<", " ").replace(">", " ").split())


def display_name(channel: str) -> str:
    name = _plain(channel)
    if not name:
        return "the streamer"
    return name[0].upper() + name[1:]


def hashtag(channel: str) -> str:
    name = _plain(channel)
    cleaned = "".join(ch for ch in name if ch.isalnum())
    if not cleaned:
        return "Twitch"
    return cleaned[0].upper() + cleaned[1:]


def twitch_offset(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}h{minutes}m{secs}s"


def build_tags(channel: str) -> list[str]:
    name = display_name(channel)
    tags = [
        name,
        "Twitch",
        "Twitch clips",
        "Twitch moments",
        "Shorts",
        "YouTube Shorts",
        "funny",
        "Chat Explodes",
    ]
    return [tag.replace("<", "").replace(">", "") for tag in tags if tag.strip()]


def build_description(*, channel: str, vod_id: str, start: float, stream_title: str = "") -> str:
    name = display_name(channel)
    login = _plain(channel).casefold()
    stream = _plain(stream_title) or "VOD"
    vod = _plain(vod_id)
    twitch = f"https://www.twitch.tv/{login}" if login else "https://www.twitch.tv"
    if vod:
        vod_link = f"https://www.twitch.tv/videos/{vod}?t={twitch_offset(start)}"
    else:
        vod_link = twitch
    text = "\n".join(
        [
            f"Clip from {name}",
            f"Twitch: {twitch}",
            f"Stream: {stream}",
            f"VOD: {vod_link}",
            "",
            f"All credit goes to {name}. Clip edited by Chat Explodes.",
            "",
            "If you're the creator and want this removed, contact me and I'll take it down.",
            "",
            "🔔 Subscribe for the funniest Twitch moments: @ChatExplodesMoments",
            "",
            f"#shorts #Twitch #{hashtag(channel)} #TwitchClips",
            "",
            "TAGS",
            ", ".join(build_tags(channel)),
        ]
    )
    return text.replace("<", "").replace(">", "")


def parse_loudnorm(stderr: str) -> dict | None:
    raw = stderr or ""
    start = raw.rfind("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or "input_i" not in data:
        return None
    return data


def _measured(measured: dict, key: str, default: float) -> float:
    try:
        value = float(measured[key])
    except (KeyError, TypeError, ValueError):
        return default
    if value != value or value in {float("inf"), float("-inf")}:
        return default
    return value


def loudnorm_filter(measured: dict | None) -> str:
    base = "loudnorm=I=-14:TP=-1:LRA=11"
    if not measured:
        return base
    return (
        f"{base}:measured_I={_measured(measured, 'input_i', -14):.2f}:"
        f"measured_TP={_measured(measured, 'input_tp', -1):.2f}:"
        f"measured_LRA={_measured(measured, 'input_lra', 11):.2f}:"
        f"measured_thresh={_measured(measured, 'input_thresh', -20):.2f}:"
        f"offset={_measured(measured, 'target_offset', 0):.2f}:linear=true"
    )
