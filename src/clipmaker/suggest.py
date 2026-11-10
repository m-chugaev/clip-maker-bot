from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from clipmaker.clips import ViewerClip
from clipmaker.moments import ChatMessage
from clipmaker.timeparse import format_hms

BIN_SECONDS = 10
CHAT_LAG = 8.0
MIN_WINDOW = 30.0
MAX_WINDOW = 60.0
DEFAULT_WINDOW = 45.0
PAGE_SIZE = 10
MAX_MOMENTS = 40
SEGMENT_SECONDS = 3600
SEGMENT_KEEP = 10
_CACHE_VERSION = 1
BASELINE_RADIUS = 18
SEED_Z = 2.0
SEED_COUNT = 4
SEED_RATIO = 2.5

SUGGEST_STAGES: tuple[tuple[str, str], ...] = (
    ("clips", "📎 клипы зрителей"),
    ("chat", "💬 чат"),
    ("rank", "🔥 отбор"),
)

_HOT = re.compile(r"(kekw|\blul\b|omegalul|lmao|ахах|!{3,})", re.IGNORECASE)
_ADJUST = re.compile(r"\s*(\d+)\s+([+-]\d+)(?:\s+([+-]\d+))?\s*")


@dataclass(frozen=True)
class Signal:
    kind: str
    start: float
    end: float
    score: float
    clip_count: int = 0
    chat_ratio: float = 0.0
    audio: float = 0.0


@dataclass(frozen=True)
class Moment:
    start: float
    end: float
    score: float
    clip_count: int = 0
    chat_ratio: float = 0.0
    audio: float = 0.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def is_hot(text: str) -> bool:
    return _HOT.search(text.casefold()) is not None


def is_caps(text: str) -> bool:
    letters = [char for char in text if char.isalpha()]
    if len(letters) < 4:
        return False
    upper = sum(1 for char in letters if char.isupper())
    return upper / len(letters) >= 0.6


def suggest_moments(
    clips: list[ViewerClip],
    messages: list[ChatMessage],
    duration: float,
    extra: list[Signal] | None = None,
    limit: int = MAX_MOMENTS,
    window: tuple[float, float] | None = None,
) -> list[Moment]:
    if duration <= 0:
        return []
    signals = clip_signals(clips, duration, window) + chat_signals(messages, duration, window)
    if extra:
        signals.extend(extra)
    return merge_signals(signals, duration, limit=limit)


def clip_signals(
    clips: list[ViewerClip],
    duration: float,
    window: tuple[float, float] | None = None,
) -> list[Signal]:
    groups: list[dict[str, float]] = []
    ordered = sorted(clips, key=lambda item: (item.offset, -item.views))
    origin = None if window is None else window[0]
    limit = None if window is None else window[1]
    for clip in ordered:
        start = clip.offset
        if origin is not None and (start < origin or start >= (limit or 0)):
            continue
        end = clip.offset + max(1.0, clip.duration)
        if start >= duration:
            continue
        end = min(end, duration)
        if end - start < 1:
            continue
        if groups and start <= groups[-1]["end"] + 5:
            group = groups[-1]
            group["end"] = max(group["end"], end)
            group["views"] += max(0, clip.views)
            group["count"] += 1
            if clip.views >= group["best_views"]:
                group["best_views"] = clip.views
                group["anchor"] = start
            group["start"] = min(group["start"], start)
            continue
        groups.append(
            {
                "start": start,
                "end": end,
                "views": float(max(0, clip.views)),
                "count": 1.0,
                "best_views": float(max(0, clip.views)),
                "anchor": start,
            }
        )
    signals: list[Signal] = []
    for group in groups:
        span = group["end"] - group["anchor"]
        lead = 3.0 if span < 50 else 0.0
        begin, finish = _cover(group["anchor"], min(group["end"], group["anchor"] + max(span, 15)), duration, lead)
        score = math.log1p(group["views"]) + 0.2 * group["count"]
        signals.append(
            Signal(
                "clips",
                begin,
                finish,
                score,
                clip_count=int(group["count"]),
            )
        )
    return signals


def chat_signals(
    messages: list[ChatMessage],
    duration: float,
    window: tuple[float, float] | None = None,
) -> list[Signal]:
    origin = 0.0 if window is None else max(0.0, window[0])
    limit = duration if window is None else min(duration, window[1])
    span = limit - origin
    if span <= 0:
        return []
    bins = max(1, int(math.ceil(span / BIN_SECONDS)))
    counts = [0] * bins
    hot = [0] * bins
    caps = [0] * bins
    for message in messages:
        if message.t < origin or message.t >= limit:
            continue
        index = int((message.t - origin) // BIN_SECONDS)
        if index < 0 or index >= bins:
            continue
        counts[index] += 1
        if is_hot(message.text):
            hot[index] += 1
        if is_caps(message.text):
            caps[index] += 1
    baseline = [_baseline(counts, index) for index in range(bins)]
    excess = [counts[index] - baseline[index] for index in range(bins)]
    scale = max(1.0, _spread(excess))
    seeds: list[int] = []
    interest: list[float] = []
    ratios: list[float] = []
    for index in range(bins):
        z = excess[index] / scale
        boost = _boost(hot[index], caps[index], counts[index])
        score = max(0.0, z) * boost
        ratio = _ratio(counts[index], baseline[index])
        interest.append(score)
        ratios.append(ratio)
        if z >= SEED_Z and counts[index] >= SEED_COUNT and ratio >= SEED_RATIO:
            seeds.append(index)
    signals: list[Signal] = []
    for cluster in _clusters(seeds):
        peak = max(cluster, key=lambda index: interest[index])
        first = origin + cluster[0] * BIN_SECONDS
        last = origin + (cluster[-1] + 1) * BIN_SECONDS
        begin, finish = _cover(float(first), float(last), duration, CHAT_LAG)
        signals.append(
            Signal(
                "chat",
                begin,
                finish,
                interest[peak],
                chat_ratio=ratios[peak],
            )
        )
    return signals


def merge_signals(signals: list[Signal], duration: float, limit: int = MAX_MOMENTS) -> list[Moment]:
    groups: list[list[Signal]] = []
    for signal in sorted(signals, key=lambda item: item.score, reverse=True):
        if signal.end <= signal.start:
            continue
        placed = False
        for group in groups:
            if _compatible(signal, group[0]):
                group.append(signal)
                placed = True
                break
        if not placed:
            groups.append([signal])
    moments = [_moment(group, duration) for group in groups]
    moments.sort(key=lambda item: (-item.score, item.start))
    return moments[:limit]


def segment_spans(
    duration: float,
    windows: Sequence[tuple[float, float]] | None = None,
    size: float = SEGMENT_SECONDS,
) -> list[tuple[float, float]]:
    if duration <= 0 or size <= 0:
        return []
    bounds = [(0.0, duration)] if not windows else _merge_bounds(windows, duration)
    pieces: list[tuple[float, float]] = []
    for left, right in bounds:
        cursor = left
        while right - cursor > 0.05:
            stop = min(right, cursor + size)
            if stop <= cursor:
                break
            pieces.append((cursor, stop))
            cursor = stop
    return pieces


def gather_moments(
    duration: float,
    spans: Sequence[tuple[float, float]],
    clips: list[ViewerClip],
    fetch_messages: Callable[[float, float], list[ChatMessage]],
    *,
    keep: int = SEGMENT_KEEP,
    cache_get: Callable[[float, float], list[Moment] | None] | None = None,
    cache_put: Callable[[float, float, list[Moment]], None] | None = None,
) -> list[Moment]:
    groups: list[list[Moment]] = []
    for start, end in spans:
        cached = cache_get(start, end) if cache_get is not None else None
        if cached is not None:
            groups.append(list(cached)[:keep])
            continue
        messages = fetch_messages(start, end)
        found = suggest_moments(
            [clip for clip in clips if start <= clip.offset < end],
            messages,
            duration,
            window=(start, end),
            limit=keep,
        )
        del messages
        if cache_put is not None:
            cache_put(start, end, found)
        groups.append(found)
    return merge_segment_moments(groups, duration)


def merge_segment_moments(groups: Sequence[Sequence[Moment]], duration: float, limit: int = MAX_MOMENTS) -> list[Moment]:
    signals = [
        Signal(
            "segment",
            moment.start,
            moment.end,
            moment.score,
            moment.clip_count,
            moment.chat_ratio,
            moment.audio,
        )
        for group in groups
        for moment in group
    ]
    return merge_signals(signals, duration, limit=limit)


def chat_progress(offset: float, total: float, index: int = 1, count: int = 1) -> str:
    clock = f"{_progress_clock(offset, total)} / {_progress_clock(total, total)}"
    if count > 1:
        return f"{index}/{count} · {clock}"
    return clock


def segment_cache_path(data_dir: Path, video_id: str, start: float, end: float) -> Path:
    safe = re.sub(r"[^0-9A-Za-z_-]", "", str(video_id)) or "vod"
    return Path(data_dir) / "cache" / safe / f"seg-{int(start)}-{int(end)}.json"


def read_segment_cache(path: Path, video_id: str, start: float, end: float) -> list[Moment] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    if not isinstance(data, dict) or data.get("v") != _CACHE_VERSION:
        return None
    if str(data.get("video_id") or "") != str(video_id):
        return None
    if abs(float(data.get("start") or -1) - start) > 1 or abs(float(data.get("end") or -1) - end) > 1:
        return None
    rows = data.get("moments")
    if not isinstance(rows, list):
        return None
    moments: list[Moment] = []
    for row in rows:
        if not isinstance(row, dict):
            return None
        try:
            moments.append(
                Moment(
                    float(row["start"]),
                    float(row["end"]),
                    float(row.get("score") or 0),
                    int(row.get("clip_count") or 0),
                    float(row.get("chat_ratio") or 0),
                    float(row.get("audio") or 0),
                )
            )
        except (KeyError, TypeError, ValueError):
            return None
    return moments


def write_segment_cache(path: Path, video_id: str, start: float, end: float, moments: Sequence[Moment]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "v": _CACHE_VERSION,
        "video_id": str(video_id),
        "start": start,
        "end": end,
        "moments": [
            {
                "start": item.start,
                "end": item.end,
                "score": item.score,
                "clip_count": item.clip_count,
                "chat_ratio": item.chat_ratio,
                "audio": item.audio,
            }
            for item in moments
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _merge_bounds(windows: Sequence[tuple[float, float]], duration: float) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(windows):
        left = max(0.0, start)
        right = min(duration, end)
        if right <= left:
            continue
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
            continue
        merged.append((left, right))
    return merged


def _progress_clock(seconds: float, total: float) -> str:
    whole = max(0, int(round(max(0.0, min(seconds, total if total > 0 else seconds)))))
    if total >= 3600:
        hours, rem = divmod(whole, 3600)
        minutes, secs = divmod(rem, 60)
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return format_hms(whole)


def format_moments(
    vod_id: str,
    moments: list[Moment] | tuple[Moment, ...],
    page: int,
    selected: set[int] | None = None,
    page_size: int = PAGE_SIZE,
) -> str:
    chosen = selected or set()
    start = page * page_size
    lines: list[str] = []
    for offset, moment in enumerate(moments[start : start + page_size]):
        index = start + offset
        mark = "✅ " if index in chosen else ""
        reason = moment_reason(moment)
        tail = f" · {reason}" if reason else ""
        lines.append(
            f"{mark}{offset + 1}. {format_clock(moment.start)} · {format_duration(moment.duration)}{tail}\n"
            f"{twitch_link(vod_id, moment.start)}"
        )
    return "\n".join(lines)


def moment_buttons(
    total: int,
    page: int,
    selected: set[int] | None = None,
    page_size: int = PAGE_SIZE,
) -> list[list[tuple[str, str]]]:
    chosen = selected or set()
    start = max(0, page) * page_size
    count = min(page_size, max(0, total - start))
    rows: list[list[tuple[str, str]]] = []
    row: list[tuple[str, str]] = []
    for offset in range(count):
        index = start + offset
        label = f"✅ {offset + 1}" if index in chosen else str(offset + 1)
        row.append((label, f"mom:{index}"))
        if len(row) == 5:
            rows.append(row)
            row = []
    if row:
        rows.append(row)
    actions: list[tuple[str, str]] = []
    if page > 0:
        actions.append(("Назад", "mom:back"))
    actions.append(("Сделать выбранные", "mom:go"))
    if start + page_size < total:
        actions.append(("Ещё 10", "mom:more"))
    if actions:
        rows.append(actions)
    return rows


def moment_reason(moment: Moment) -> str:
    parts: list[str] = []
    if moment.clip_count:
        parts.append(f"📎 {_clips_phrase(moment.clip_count)}")
    if moment.chat_ratio > 0:
        parts.append(f"🔥 чат {format_factor(moment.chat_ratio)}")
    if moment.audio > 0:
        parts.append("🔊 звук")
    return " · ".join(parts)


def parse_adjust(text: str) -> tuple[int, int, int] | None:
    match = _ADJUST.fullmatch(text or "")
    if not match:
        return None
    number = int(match.group(1))
    first = int(match.group(2))
    second = match.group(3)
    if number < 1:
        return None
    if second is None:
        if first < 0:
            return number, first, 0
        return number, 0, first
    return number, first, int(second)


def adjust_index(number: int, page: int, total: int, page_size: int = PAGE_SIZE) -> int | None:
    if number < 1 or number > page_size:
        return None
    index = page * page_size + number - 1
    if index < 0 or index >= total:
        return None
    return index


def shift_moment(
    moment: Moment,
    start_delta: float,
    end_delta: float,
    duration: float,
    max_len: float = 180.0,
) -> Moment:
    start = moment.start + start_delta
    end = moment.end + end_delta
    if duration > 0:
        start = min(max(0.0, start), duration)
        end = min(max(0.0, end), duration)
    else:
        start = max(0.0, start)
        end = max(0.0, end)
    if end < start:
        end = start
    floor = min(5.0, duration) if duration > 0 else 5.0
    if end - start < floor:
        end = start + floor
        if duration > 0 and end > duration:
            end = duration
            start = max(0.0, end - floor)
    cap = max(floor, max_len)
    if end - start > cap:
        end = start + cap
        if duration > 0 and end > duration:
            end = duration
            start = max(0.0, end - cap)
    return replace(moment, start=start, end=end)


def format_clock(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_duration(seconds: float) -> str:
    total = max(1, int(round(seconds)))
    if total < 60:
        return f"{total}с"
    minutes, secs = divmod(total, 60)
    if secs == 0:
        return f"{minutes}м"
    return f"{minutes}м{secs:02d}с"


def format_factor(value: float) -> str:
    rounded = round(max(0.0, value), 1)
    if rounded >= 10 or abs(rounded - round(rounded)) < 0.05:
        return f"×{int(round(rounded))}"
    return f"×{rounded:.1f}"


def twitch_link(vod_id: str, start: float) -> str:
    return f"https://www.twitch.tv/videos/{vod_id}?t={twitch_t(start)}"


def twitch_t(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes}m{secs}s"
    if minutes:
        return f"{minutes}m{secs}s"
    return f"{secs}s"


def _clips_phrase(count: int) -> str:
    number = abs(int(count))
    mod10 = number % 10
    mod100 = number % 100
    if mod10 == 1 and mod100 != 11:
        word = "клип"
    elif mod10 in {2, 3, 4} and mod100 not in {12, 13, 14}:
        word = "клипа"
    else:
        word = "клипов"
    return f"{number} {word} зрителей"


def _cover(start: float, end: float, duration: float, lead: float) -> tuple[float, float]:
    span = max(1.0, end - start)
    length = DEFAULT_WINDOW
    if span + lead > length:
        length = min(MAX_WINDOW, span + lead)
    length = max(MIN_WINDOW, length)
    begin = max(0.0, start - lead)
    finish = begin + length
    if finish < end:
        finish = end
    if finish - begin > MAX_WINDOW:
        finish = begin + MAX_WINDOW
    if duration > 0 and finish > duration:
        finish = duration
        if finish - begin < min(MIN_WINDOW, duration):
            begin = max(0.0, finish - min(MIN_WINDOW, duration))
    if finish <= begin:
        finish = min(duration or begin + 1, begin + 1)
    return begin, finish


def _compatible(left: Signal, right: Signal) -> bool:
    gap = max(left.start, right.start) - min(left.end, right.end)
    if gap > 8:
        return False
    union = max(left.end, right.end) - min(left.start, right.start)
    return union <= MAX_WINDOW + 8


def _moment(group: list[Signal], duration: float) -> Moment:
    anchor = group[0]
    start = anchor.start
    end = anchor.end
    score = 0.0
    clip_count = 0
    chat_ratio = 0.0
    audio = 0.0
    for signal in group:
        score += signal.score
        clip_count += signal.clip_count
        chat_ratio = max(chat_ratio, signal.chat_ratio)
        audio = max(audio, signal.audio)
        start, end = _expand(start, end, signal.start, signal.end)
    if duration > 0 and end > duration:
        end = duration
    if end - start < min(MIN_WINDOW, duration or MIN_WINDOW) and (duration <= 0 or duration >= MIN_WINDOW):
        end = min(duration or start + MIN_WINDOW, start + MIN_WINDOW)
        if duration > 0 and end > duration:
            end = duration
            start = max(0.0, end - MIN_WINDOW)
    return Moment(start, end, score, clip_count, chat_ratio, audio)


def _expand(start: float, end: float, other_start: float, other_end: float) -> tuple[float, float]:
    begin = min(start, other_start)
    finish = max(end, other_end)
    if finish - begin <= MAX_WINDOW:
        return begin, finish
    return start, end


def _baseline(counts: list[int], index: int) -> float:
    left = counts[max(0, index - BASELINE_RADIUS) : index]
    right = counts[index + 1 : index + 1 + BASELINE_RADIUS]
    window = left + right
    if len(window) < 6:
        window = counts[:index] + counts[index + 1 :]
    if not window:
        return 0.0
    return sum(window) / len(window)


def _spread(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((item - mean) ** 2 for item in values) / len(values)
    return math.sqrt(var)


def _ratio(count: int, baseline: float) -> float:
    if baseline >= 0.25:
        return count / baseline
    return float(count)


def _boost(hot: int, caps: int, count: int) -> float:
    if count <= 0:
        return 1.0
    return 1.0 + min(1.5, hot / count) + 0.5 * (caps / count)


def _clusters(seeds: list[int]) -> list[list[int]]:
    groups: list[list[int]] = []
    for index in seeds:
        if groups and (index - groups[-1][-1]) * BIN_SECONDS <= 20:
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups
