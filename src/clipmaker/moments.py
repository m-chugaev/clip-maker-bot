from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

LAUGH_RE = re.compile(
    r"(?ix)("
    r"\bl+o+l+\b|"
    r"\bl+m+a+o+\b|"
    r"\bl+m+f+a+o+\b|"
    r"\bkekw\b|"
    r"\bomegalul\b|"
    r"\bomegalaugh\b|"
    r"\brofl\b|"
    r"\bicant\b|"
    r"\bi\s*can'?t\b|"
    r"\bahah+a*\b|"
    r"\bhaha+h*\b|"
    r"\bhehe+h*\b|"
    r"\bwheeze\b|"
    r"\bаха+х+\b|"
    r"\bха+х+а*\b|"
    r"\bло+л+\b|"
    r"😂|🤣|💀|😭|😹"
    r")"
)


@dataclass(frozen=True)
class ChatMessage:
    t: int
    user: str
    text: str


@dataclass(frozen=True)
class WindowScore:
    start: float
    end: float
    chat: int
    laughs: int
    chat_z: float
    laugh_z: float
    loud_max: float
    burst: float
    burst_z: float
    score: float


@dataclass(frozen=True)
class Candidate:
    start: float
    end: float
    score: float
    chat_per_sec: float
    baseline_per_sec: float
    laugh_share: float
    quote: str


def is_laugh(text: str) -> bool:
    return bool(text and LAUGH_RE.search(text))


def _zscores(values: list[float]) -> list[float]:
    if not values:
        return []
    mean = sum(values) / len(values)
    var = sum((item - mean) ** 2 for item in values) / len(values)
    sd = var ** 0.5
    if sd < 1e-9:
        return [0.0 for _ in values]
    return [(item - mean) / sd for item in values]


def score_windows(
    messages: list[ChatMessage],
    loud_times: list[float],
    loud_levels: list[float],
    duration: float,
    window: float = 30.0,
    step: float = 10.0,
) -> list[WindowScore]:
    if duration <= 0:
        return []
    edges = [second for second in range(int(duration) + 1)]
    chat = [0 for _ in edges]
    laughs = [0 for _ in edges]
    for message in messages:
        if 0 <= message.t < len(chat):
            chat[message.t] += 1
            if is_laugh(message.text):
                laughs[message.t] += 1
    finite = [level for level in loud_levels if level > -100]
    if finite:
        ordered = sorted(finite)
        loud_thr = ordered[min(len(ordered) - 1, int(0.75 * (len(ordered) - 1)))]
    else:
        loud_thr = -20.0
    starts: list[float] = []
    cursor = 0.0
    while cursor + window <= duration + 1e-6:
        starts.append(cursor)
        cursor += step
    if not starts:
        starts = [0.0]
    chat_counts: list[float] = []
    laugh_counts: list[float] = []
    loud_maxes: list[float] = []
    bursts: list[float] = []
    for start in starts:
        end = start + window
        lo = max(0, int(start))
        hi = min(len(chat), int(end))
        chat_counts.append(float(sum(chat[lo:hi])))
        laugh_counts.append(float(sum(laughs[lo:hi])))
        levels = [level for time, level in zip(loud_times, loud_levels) if start <= time < end]
        if levels:
            loud_maxes.append(max(levels))
            bursts.append(sum(1 for level in levels if level >= loud_thr) / len(levels))
        else:
            loud_maxes.append(-120.0)
            bursts.append(0.0)
    chat_z = _zscores(chat_counts)
    laugh_z = _zscores(laugh_counts)
    burst_z = _zscores(bursts)
    windows: list[WindowScore] = []
    for index, start in enumerate(starts):
        score = chat_z[index] + laugh_z[index] + 0.5 * burst_z[index]
        windows.append(
            WindowScore(
                start=start,
                end=min(duration, start + window),
                chat=int(chat_counts[index]),
                laughs=int(laugh_counts[index]),
                chat_z=chat_z[index],
                laugh_z=laugh_z[index],
                loud_max=loud_maxes[index],
                burst=bursts[index],
                burst_z=burst_z[index],
                score=score,
            )
        )
    return windows


def candidate_bounds(
    peak_start: float,
    peak_end: float,
    duration: float,
    min_len: float = 20.0,
    max_len: float = 45.0,
) -> tuple[float, float]:
    span = max(peak_end, peak_start + min_len)
    mid = (peak_start + min(span, peak_start + max_len)) / 2
    lo = max(0.0, mid - max_len / 2)
    hi = min(duration, lo + max_len)
    lo = max(0.0, hi - max_len)
    if hi - lo < min_len:
        hi = min(duration, lo + min_len)
        lo = max(0.0, hi - min_len)
    return lo, hi


def top_quote(messages: list[ChatMessage], start: float, end: float) -> str:
    counter: Counter[str] = Counter()
    for message in messages:
        if start <= message.t < end:
            text = " ".join((message.text or "").split())
            if text:
                counter[text] += 1
    if not counter:
        return ""
    text, _count = counter.most_common(1)[0]
    return text[:80]


def propose_candidates(
    messages: list[ChatMessage],
    loud_times: list[float],
    loud_levels: list[float],
    duration: float,
    limit: int = 6,
) -> list[Candidate]:
    windows = score_windows(messages, loud_times, loud_levels, duration)
    if not windows:
        return []
    total_chat = sum(window.chat for window in windows)
    total_span = sum(max(0.1, window.end - window.start) for window in windows)
    baseline = total_chat / total_span if total_span else 0.0
    ranked = sorted(windows, key=lambda window: window.score, reverse=True)
    seeds = [
        window
        for window in ranked
        if window.score >= 1.2 or window.laugh_z >= 1.5 or (window.chat_z >= 1.8 and window.laughs >= 3)
    ]
    if not seeds:
        seeds = ranked[:limit]
    picked: list[Candidate] = []
    used: list[float] = []
    for window in seeds:
        if any(abs(window.start - previous) < 40 for previous in used):
            continue
        used.append(window.start)
        lo, hi = candidate_bounds(window.start, window.end, duration)
        span = max(0.1, hi - lo)
        chat_count = sum(1 for message in messages if lo <= message.t < hi)
        laugh_count = sum(1 for message in messages if lo <= message.t < hi and is_laugh(message.text))
        picked.append(
            Candidate(
                start=lo,
                end=hi,
                score=window.score,
                chat_per_sec=chat_count / span,
                baseline_per_sec=baseline,
                laugh_share=(laugh_count / chat_count) if chat_count else 0.0,
                quote=top_quote(messages, lo, hi),
            )
        )
        if len(picked) >= limit:
            break
    return picked


def button_label(candidate: Candidate) -> str:
    from clipmaker.timeparse import format_hms

    quote = candidate.quote.strip() or "без цитаты"
    return f"{format_hms(candidate.start)} {quote}"[:60]
