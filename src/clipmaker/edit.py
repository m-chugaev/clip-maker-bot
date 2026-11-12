from __future__ import annotations

import json
import re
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


_DANGLING = {
    "a",
    "an",
    "the",
    "of",
    "to",
    "at",
    "in",
    "on",
    "for",
    "and",
    "or",
    "but",
    "with",
    "from",
    "my",
    "your",
    "his",
    "her",
    "its",
    "this",
    "that",
    "i",
    "is",
    "are",
    "was",
    "be",
    "if",
    "as",
    "by",
    "into",
    "it",
}
_FILLERS = {
    "okay",
    "ok",
    "um",
    "uh",
    "uhm",
    "so",
    "well",
    "yeah",
    "hey",
    "hi",
    "hello",
    "like",
    "alright",
    "right",
    "wait",
}
_POWER = {
    "nobody",
    "never",
    "always",
    "worst",
    "best",
    "only",
    "almost",
    "died",
    "dead",
    "fire",
    "failed",
    "broke",
    "ruined",
    "instantly",
    "seconds",
}


def energy_track(pcm: np.ndarray, sample_rate: int = 16000, hop: float = 0.25) -> list[tuple[float, float]]:
    if pcm.size == 0 or sample_rate <= 0:
        return []
    step = max(1, int(hop * sample_rate))
    tracks: list[tuple[float, float]] = []
    for offset in range(0, int(pcm.size), step):
        chunk = pcm[offset : offset + step]
        if chunk.size == 0:
            continue
        samples = chunk.astype(np.float64)
        rms = float(np.sqrt(np.mean(np.square(samples))))
        tracks.append((offset / sample_rate, rms))
    return tracks


def _speech_score(words: list[Word], start: float, end: float) -> float:
    score = 0.0
    for word in words:
        mid = (word.start + word.end) / 2
        if start <= mid <= end:
            score += 1.0
            if any(mark in word.word for mark in "!?"):
                score += 2.0
            token = clean_word(word.word)
            if token and censor_word(token) != token:
                score += 1.5
    return score


def _loud_score(energy: list[tuple[float, float]], start: float, end: float, scale: float) -> float:
    if scale <= 1e-8:
        return 0.0
    samples = [rms for moment, rms in energy if start <= moment <= end]
    if not samples:
        return 0.0
    peak = max(samples) / scale
    mean = (sum(samples) / len(samples)) / scale
    return peak * 16.0 + mean * 2.0


def pick_hook(
    words: list[Word],
    duration: float,
    window: float = HOOK_SECONDS,
    energy: list[tuple[float, float]] | None = None,
) -> tuple[float, float]:
    duration = max(0.0, float(duration))
    if duration <= window:
        return (0.0, duration)
    levels = list(energy or [])
    if not words and not levels:
        start = max(0.0, duration - window)
        return (start, start + window)
    scale = max((rms for _moment, rms in levels), default=0.0)
    best_start = 0.0
    best_score = -1.0
    start = 0.0
    while start <= duration - window + 1e-6:
        speech = _speech_score(words, start, start + window)
        if levels:
            score = speech * 0.5 + _loud_score(levels, start, start + window, scale)
            score += (start / duration) * 0.01
        else:
            score = start / duration + speech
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


def _core(token: str) -> str:
    return token.strip(".,!?;:\"'“”").casefold()


def _dangling_end(token: str) -> bool:
    core = _core(token)
    return core in _DANGLING or len(core) == 1


def _contains_slice(haystack: list[str], needle: list[str]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    width = len(needle)
    return any(haystack[index : index + width] == needle for index in range(len(haystack) - width + 1))


def trim_clause(tokens: list[str]) -> list[str]:
    cleaned = [token.strip() for token in tokens if token.strip()]
    while cleaned and _core(cleaned[0]) in _FILLERS:
        cleaned.pop(0)
    while cleaned and _dangling_end(cleaned[-1]):
        cleaned.pop()
    if len(cleaned) > 8:
        cleaned = cleaned[-8:]
        while cleaned and (_core(cleaned[0]) in _FILLERS or _core(cleaned[0]) in _DANGLING):
            cleaned.pop(0)
        while cleaned and _dangling_end(cleaned[-1]):
            cleaned.pop()
    if cleaned:
        cleaned[-1] = cleaned[-1].rstrip(",;:")
        if not _core(cleaned[-1]):
            cleaned.pop()
    return cleaned


def _title_window(tokens: list[str]) -> list[str] | None:
    cleaned = [token.strip() for token in tokens if token.strip()]
    best: list[str] | None = None
    best_key: tuple[int, int] | None = None
    for start, token in enumerate(cleaned):
        if _core(token) in _FILLERS:
            continue
        for length in (3, 4, 5):
            end = start + length
            if end > len(cleaned) or _dangling_end(cleaned[end - 1]):
                continue
            chunk = list(cleaned[start:end])
            chunk[-1] = chunk[-1].rstrip(",;:")
            if not _core(chunk[-1]) or _dangling_end(chunk[-1]):
                continue
            while len(chunk) > 3 and _core(chunk[0]) in {"a", "an", "the"}:
                chunk.pop(0)
            key = (end, len(chunk))
            if best_key is None or key > best_key:
                best_key = key
                best = chunk
    return best


def _clause_title(tokens: list[str], first: str) -> str | None:
    chosen = _title_window(tokens)
    if not chosen:
        return None
    title = " ".join(chosen).upper().replace("<", "").replace(">", "")
    parts = title.split()
    if not 3 <= len(parts) <= 5 or _dangling_end(parts[-1]):
        return None
    if title.casefold() == first:
        return None
    return title


def hook_title(words: list[Word]) -> str:
    phrases = _phrases(words)
    if not phrases:
        return "WHAT JUST HAPPENED"
    first = " ".join(phrases[0]).casefold()
    for phrase in phrases[1:]:
        title = _clause_title(phrase, first)
        if title:
            return title
    flat = [token for phrase in phrases for token in phrase]
    for candidate in (flat[max(1, len(flat) // 2) :], flat[3:]):
        title = _clause_title(candidate, first)
        if title and title.casefold() != first:
            return title
    return "WHAT JUST HAPPENED"


def transcript_cores(words: list[Word]) -> list[str]:
    return [_core(token) for phrase in _phrases(words) for token in phrase]


def first_spoken_line(words: list[Word]) -> str:
    phrases = _phrases(words)
    if not phrases:
        return ""
    return " ".join(phrases[0])


def accepts_title(title: str, words: list[Word]) -> str | None:
    normalized = normalize_title(title)
    if not normalized:
        return None
    parts = normalized.split()
    if not 3 <= len(parts) <= 5:
        return None
    if _core(parts[0]) in _FILLERS or _dangling_end(parts[-1]):
        return None
    cores = [_core(part) for part in parts]
    spoken = transcript_cores(words)
    if _contains_slice(spoken, cores):
        return None
    first = [_core(token) for token in first_spoken_line(words).split()]
    if first and (cores == first or _contains_slice(first, cores) or _contains_slice(cores, first)):
        return None
    return normalized


def score_title(title: str) -> float:
    parts = title.split()
    score = 3.0 - abs(len(parts) - 5)
    if any(any(ch.isdigit() for ch in part) for part in parts):
        score += 2.0
    score += sum(1.0 for part in parts if _core(part) in _POWER)
    return score


def best_title(candidates: list[str], words: list[Word]) -> str | None:
    chosen: str | None = None
    chosen_score = -1.0
    for candidate in candidates:
        accepted = accepts_title(candidate, words)
        if not accepted:
            continue
        score = score_title(accepted)
        if chosen is None or score > chosen_score:
            chosen = accepted
            chosen_score = score
    return chosen


def parse_title_response(content: str) -> list[str]:
    text = (content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
    raw: list = []
    if isinstance(data, dict):
        raw = data.get("titles") if isinstance(data.get("titles"), list) else []
    elif isinstance(data, list):
        raw = data
    titles = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            titles.append(item.strip())
    return titles[:8]


def normalize_title(text: str) -> str | None:
    parts = (text or "").replace("<", " ").replace(">", " ").split()
    if not 3 <= len(parts) <= 8:
        return None
    if _dangling_end(parts[-1]):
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


def plan_edit(
    words: list[Word],
    duration: float,
    energy: list[tuple[float, float]] | None = None,
) -> EditPlan:
    duration = max(0.0, float(duration))
    hook = pick_hook(words, duration, energy=energy)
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
