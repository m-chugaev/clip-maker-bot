from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, replace

import numpy as np

from clipmaker.subs import Word, censor_word, clean_word, sentence_end

logger = logging.getLogger(__name__)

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
FPS = 60.0
PRE_ROLL = 0.10
POST_ROLL = 0.15
MIN_ROLL = 0.06
MAX_SNAP = 0.6
PHRASE_GAP = 0.30
PHRASE_EXT_MAX = 1.5
MIN_SKIP = 0.8
MIN_SEG = 1.2
MIN_EVENT_GAP = 1.2
MAX_EVENTS_10S = 3
PROTECT_BEFORE = 1.5
PROTECT_AFTER = 1.0
XFADE = 0.020
XFADE_STEP = 0.080
STEP_DB = 8.0
LOUD_PAUSE_DBFS = -30.0
MAX_REMOVE_FRAC = 0.35
SNAP_WINDOW = 0.06
QUIET_WINDOW = 0.010


@dataclass(frozen=True)
class Segment:
    kind: str
    start: float
    end: float
    zoom: float
    face: bool
    fade_in: bool
    fade: float = XFADE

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
    punchline: tuple[float, float] | None = None
    protect: tuple[float, float] | None = None

    @property
    def duration(self) -> float:
        return sum(segment.duration for segment in self.segments)


def cut_pauses(
    words: list[Word],
    duration: float,
    threshold: float = PAUSE_THRESHOLD,
    keep: float = PAUSE_KEEP,
    pcm: np.ndarray | None = None,
    sample_rate: int = 16000,
) -> list[tuple[float, float]]:
    if threshold <= 0 or keep < 0:
        return []
    return list(plan_keeps(words, duration, pcm=pcm, sample_rate=sample_rate).keeps)


def fit_length(
    keeps: list[tuple[float, float]],
    *,
    hook_len: float,
    flash: float = FLASH_SECONDS,
    cap: float = MAX_OUTPUT_SECONDS,
    floor: float = 0.0,
) -> list[tuple[float, float]]:
    rows = [(float(start), float(end)) for start, end in keeps if end - start > 0.04]
    budget = cap - max(0.0, hook_len) - flash
    if floor > budget:
        budget = floor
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


_LOUD_LINEAR = 10 ** (LOUD_PAUSE_DBFS / 20.0)


@dataclass(frozen=True)
class EditLog:
    source: float
    kept: float
    removed: float
    cuts: int
    loud: int
    phrase: int
    payoff: int
    min_skip: int
    keeps: tuple[tuple[float, float], ...]
    punchline: tuple[float, float] | None
    protect: tuple[float, float] | None


def _frame(moment: float) -> float:
    return round(float(moment) * FPS) / FPS


def _clamp_frame(moment: float, lo: float, hi: float) -> float:
    lo = float(lo)
    hi = max(lo, float(hi))
    snapped = _frame(min(hi, max(lo, moment)))
    if snapped < lo - 1e-9:
        snapped = math.ceil((lo - 1e-9) * FPS) / FPS
    if snapped > hi + 1e-9:
        snapped = math.floor((hi + 1e-9) * FPS) / FPS
    return min(hi, max(lo, snapped))


def _ordered_words(words: list[Word], duration: float) -> list[Word]:
    rows: list[Word] = []
    for word in sorted(words, key=lambda item: (item.start, item.end)):
        start = min(duration, max(0.0, float(word.start)))
        end = min(duration, max(start, float(word.end)))
        if end - start < 0.02:
            continue
        rows.append(Word(start, end, word.word))
    return rows


def _rms(pcm: np.ndarray | None, start: float, end: float, sample_rate: int) -> float:
    if pcm is None or pcm.size == 0 or sample_rate <= 0 or end <= start:
        return 0.0
    left = max(0, int(round(start * sample_rate)))
    right = min(int(pcm.size), int(round(end * sample_rate)))
    if right <= left:
        return 0.0
    chunk = pcm[left:right].astype(np.float64)
    return float(np.sqrt(np.mean(np.square(chunk))))


def _dbfs(rms: float) -> float:
    if rms <= 1e-8:
        return -120.0
    return 20.0 * math.log10(min(1.0, rms))


def _gap_is_loud(pcm: np.ndarray | None, start: float, end: float, sample_rate: int) -> bool:
    if pcm is None or end - start < 0.05:
        return False
    if _rms(pcm, start, end, sample_rate) >= _LOUD_LINEAR:
        return True
    cursor = start
    while cursor < end - 0.05:
        window = min(end, cursor + 0.10)
        if window - cursor >= 0.05 and _rms(pcm, cursor, window, sample_rate) >= _LOUD_LINEAR:
            return True
        cursor += 0.05
    return False


def _first_loud(pcm: np.ndarray | None, start: float, end: float, sample_rate: int) -> float | None:
    if pcm is None:
        return None
    cursor = start
    while cursor < end - 0.05:
        window = min(end, cursor + 0.10)
        if window - cursor >= 0.05 and _rms(pcm, cursor, window, sample_rate) >= _LOUD_LINEAR:
            return cursor
        cursor += 0.05
    return None


def _last_loud(pcm: np.ndarray | None, start: float, end: float, sample_rate: int) -> float | None:
    if pcm is None:
        return None
    found: float | None = None
    cursor = start
    while cursor < end - 0.05:
        window = min(end, cursor + 0.10)
        if window - cursor >= 0.05 and _rms(pcm, cursor, window, sample_rate) >= _LOUD_LINEAR:
            found = window
        cursor += 0.05
    return found


def _refine_edge(
    pcm: np.ndarray | None,
    target: float,
    lo: float,
    hi: float,
    sample_rate: int,
) -> float:
    lo = max(0.0, lo)
    hi = max(lo, hi)
    target = min(hi, max(lo, target))
    if pcm is None or pcm.size == 0 or hi - lo < 1.0 / FPS:
        return _clamp_frame(target, lo, hi)
    window_lo = max(lo, target - min(SNAP_WINDOW, MAX_SNAP))
    window_hi = min(hi, target + min(SNAP_WINDOW, MAX_SNAP))
    best = target
    best_rms = float("inf")
    cursor = window_lo
    while cursor <= window_hi + 1e-9:
        rms = _rms(pcm, cursor, min(hi, cursor + QUIET_WINDOW), sample_rate)
        if rms < best_rms - 1e-12:
            best_rms = rms
            best = cursor
        cursor += 0.005
    if abs(best - target) > MAX_SNAP:
        best = target + math.copysign(MAX_SNAP, best - target)
    return _clamp_frame(best, lo, hi)


def _punchline_window(words: list[Word]) -> tuple[float, float] | None:
    if not words:
        return None
    if any(sentence_end(word.word) for word in words):
        end_index = max(index for index, word in enumerate(words) if sentence_end(word.word))
        start_index = 0
        for index in range(end_index - 1, -1, -1):
            if sentence_end(words[index].word):
                start_index = index + 1
                break
        return (words[start_index].start, words[end_index].end)
    start = words[-1].start
    for index in range(len(words) - 2, -1, -1):
        if words[index + 1].start - words[index].end > PAUSE_THRESHOLD:
            break
        start = words[index].start
    return (start, words[-1].end)


def _overlaps(start: float, end: float, zone: tuple[float, float] | None) -> bool:
    if zone is None:
        return False
    return end > zone[0] + 1e-3 and start < zone[1] - 1e-3


def _is_payoff(
    gap_start: float,
    gap_end: float,
    protect: tuple[float, float] | None,
    punch_start: float | None,
) -> bool:
    if punch_start is not None and abs(gap_end - punch_start) <= 0.08:
        return True
    return _overlaps(gap_start, gap_end, protect)


def _keeps_from_holes(
    duration: float,
    holes: list[tuple[float, float]],
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    cleaned: list[tuple[float, float]] = []
    for start, end in sorted(holes):
        start = min(duration, max(0.0, start))
        end = min(duration, max(start, end))
        if end - start < 0.02:
            continue
        if cleaned and start <= cleaned[-1][1] + 1e-3:
            cleaned[-1] = (cleaned[-1][0], max(cleaned[-1][1], end))
        else:
            cleaned.append((start, end))
    keeps: list[tuple[float, float]] = []
    cursor = 0.0
    for start, end in cleaned:
        if start - cursor > 0.02:
            keeps.append((cursor, start))
        cursor = max(cursor, end)
    if duration - cursor > 0.02:
        keeps.append((cursor, duration))
    return keeps, cleaned


def _drop_hole(
    holes: list[tuple[float, float]],
    target: tuple[float, float],
) -> list[tuple[float, float]]:
    kept: list[tuple[float, float]] = []
    dropped = False
    for hole in holes:
        if not dropped and abs(hole[0] - target[0]) < 1e-3 and abs(hole[1] - target[1]) < 1e-3:
            dropped = True
            continue
        kept.append(hole)
    return kept


def _merge_short(duration: float, holes: list[tuple[float, float]]) -> tuple[list[tuple[float, float]], int]:
    extra = 0
    changed = True
    while changed:
        changed = False
        keeps, holes = _keeps_from_holes(duration, holes)
        if len(keeps) < 2:
            break
        for start, end in keeps:
            if end - start >= MIN_SEG - 1e-3:
                continue
            before = next((hole for hole in holes if abs(hole[1] - start) < 0.04), None)
            after = next((hole for hole in holes if abs(hole[0] - end) < 0.04), None)
            if before is None and after is None:
                continue
            if before is None:
                drop = after
            elif after is None:
                drop = before
            else:
                before_len = before[1] - before[0]
                after_len = after[1] - after[0]
                drop = before if before_len <= after_len else after
            if drop is None:
                continue
            holes = _drop_hole(holes, drop)
            extra += 1
            changed = True
            break
    return holes, extra


def _jump_times(keeps: list[tuple[float, float]]) -> list[float]:
    times = [0.0]
    cursor = 0.0
    previous_end: float | None = None
    for start, end in keeps:
        if previous_end is not None and start - previous_end > 0.04:
            times.append(cursor)
        previous_end = end
        cursor += end - start
    return times


def _events_crowded(times: list[float]) -> bool:
    for index, moment in enumerate(times):
        if index > 0 and moment - times[index - 1] < MIN_EVENT_GAP - 1e-3:
            return True
        packed = [item for item in times if moment - 10.0 < item <= moment + 1e-6]
        if len(packed) > MAX_EVENTS_10S:
            return True
    return False


def _limit_cut_density(duration: float, holes: list[tuple[float, float]]) -> tuple[list[tuple[float, float]], int]:
    extra = 0
    while holes:
        keeps, holes = _keeps_from_holes(duration, holes)
        if not _events_crowded(_jump_times(keeps)):
            break
        shortest = min(holes, key=lambda item: (item[1] - item[0], item[0]))
        holes = _drop_hole(holes, shortest)
        extra += 1
    return holes, extra


def _apply_remove_cap(duration: float, holes: list[tuple[float, float]]) -> tuple[list[tuple[float, float]], int]:
    extra = 0
    while duration > 0 and holes:
        keeps, holes = _keeps_from_holes(duration, holes)
        removed = duration - sum(end - start for start, end in keeps)
        if removed <= duration * MAX_REMOVE_FRAC + 1e-3:
            break
        shortest = min(holes, key=lambda item: (item[1] - item[0], item[0]))
        holes = _drop_hole(holes, shortest)
        extra += 1
    return holes, extra


def _count_cuts(duration: float, keeps: list[tuple[float, float]]) -> int:
    if not keeps:
        return 1 if duration > 0.05 else 0
    cuts = 0
    if keeps[0][0] > 0.05:
        cuts += 1
    for (left_start, left_end), (right_start, _right_end) in zip(keeps, keeps[1:]):
        del left_start
        if right_start - left_end > 0.05:
            cuts += 1
    if duration - keeps[-1][1] > 0.05:
        cuts += 1
    return cuts


def _pads(gap: float, post: float, pre: float) -> tuple[float, float] | None:
    post = max(MIN_ROLL, post)
    pre = max(MIN_ROLL, pre)
    if post + pre + MIN_SKIP > gap + 1e-6:
        post = max(MIN_ROLL, min(post, gap - pre - MIN_SKIP))
        pre = max(MIN_ROLL, min(pre, gap - post - MIN_SKIP))
    if post + pre + MIN_SKIP > gap + 1e-6:
        return None
    return post, pre


def _quiet_ending(duration: float) -> tuple[tuple[float, float], ...]:
    if duration <= MAX_OUTPUT_SECONDS:
        return ((0.0, duration),)
    cap = max(MAX_OUTPUT_SECONDS, duration * (1.0 - MAX_REMOVE_FRAC))
    start = min(duration, max(0.0, _frame(duration - cap)))
    if duration - start + 1e-3 < cap:
        start = max(0.0, duration - cap)
    return ((start, duration),)


def plan_keeps(
    words: list[Word],
    duration: float,
    pcm: np.ndarray | None = None,
    sample_rate: int = 16000,
) -> EditLog:
    duration = max(0.0, float(duration))
    if duration <= 0:
        return EditLog(0.0, 0.0, 0.0, 0, 0, 0, 0, 0, (), None, None)
    ordered = _ordered_words(words, duration)
    punchline = _punchline_window(ordered)
    protect = None
    if punchline is not None:
        protect = (
            max(0.0, punchline[0] - PROTECT_BEFORE),
            min(duration, punchline[1] + PROTECT_AFTER),
        )
    loud = phrase = payoff = min_skip = 0
    holes: list[tuple[float, float]] = []
    punch_start = None if punchline is None else punchline[0]
    if not ordered:
        if _gap_is_loud(pcm, 0.0, duration, sample_rate):
            loud += 1
            keeps = [(0.0, duration)]
        else:
            keeps = list(_quiet_ending(duration))
        removed = max(0.0, duration - sum(end - start for start, end in keeps))
        return EditLog(
            duration,
            duration - removed,
            removed,
            _count_cuts(duration, keeps),
            loud,
            0,
            0,
            0,
            tuple(keeps),
            None,
            None,
        )
    if ordered[0].start > 0.04:
        gap_end = ordered[0].start
        if _is_payoff(0.0, gap_end, protect, punch_start):
            payoff += 1
        elif _gap_is_loud(pcm, 0.0, gap_end, sample_rate):
            loud += 1
            first = _first_loud(pcm, 0.0, gap_end, sample_rate)
            if first is not None and first >= MIN_SKIP:
                edge = _refine_edge(pcm, first, 0.0, first, sample_rate)
                if edge >= 0.02:
                    holes.append((0.0, edge))
            elif first is not None and first > 0.05:
                min_skip += 1
        else:
            cut_to = max(0.0, gap_end - max(PRE_ROLL, MIN_ROLL))
            if cut_to < MIN_SKIP:
                min_skip += 1
            else:
                edge = _refine_edge(pcm, cut_to, 0.0, max(0.0, gap_end - MIN_ROLL), sample_rate)
                if edge >= MIN_SKIP - 1e-3:
                    holes.append((0.0, edge))
                elif edge > 0.05:
                    min_skip += 1
    for index, word in enumerate(ordered[:-1]):
        nxt = ordered[index + 1]
        gap_start = word.end
        gap_end = nxt.start
        gap = gap_end - gap_start
        if gap <= PAUSE_THRESHOLD:
            continue
        if _is_payoff(gap_start, gap_end, protect, punch_start):
            payoff += 1
            continue
        if _gap_is_loud(pcm, gap_start, gap_end, sample_rate):
            loud += 1
            continue
        post = POST_ROLL
        if not sentence_end(word.word):
            if gap <= PHRASE_GAP or gap <= PHRASE_EXT_MAX:
                phrase += 1
                continue
            post = PHRASE_EXT_MAX
        pads = _pads(gap, post, PRE_ROLL)
        if pads is None:
            min_skip += 1
            continue
        post, pre = pads
        out_point = gap_start + post
        in_point = gap_end - pre
        out_point = _refine_edge(pcm, out_point, gap_start, in_point, sample_rate)
        in_point = _refine_edge(pcm, in_point, out_point, gap_end, sample_rate)
        if in_point - out_point < MIN_SKIP - 1e-6:
            min_skip += 1
            continue
        holes.append((out_point, in_point))
    if ordered[-1].end < duration - 0.04:
        tail = ordered[-1].end
        keep_until = min(duration, tail + POST_ROLL)
        if protect is not None:
            keep_until = max(keep_until, min(duration, protect[1]))
        if keep_until < duration - 0.04 and _gap_is_loud(pcm, keep_until, duration, sample_rate):
            loud += 1
            last = _last_loud(pcm, keep_until, duration, sample_rate)
            keep_until = duration if last is None else min(duration, last + POST_ROLL)
        removed_tail = duration - keep_until
        if removed_tail < 0.04:
            pass
        elif removed_tail < MIN_SKIP:
            min_skip += 1
        else:
            edge = _refine_edge(pcm, keep_until, tail, duration, sample_rate)
            if duration - edge >= MIN_SKIP - 1e-3:
                holes.append((edge, duration))
            elif duration - edge > 0.05:
                min_skip += 1
    holes, short_skips = _merge_short(duration, holes)
    min_skip += short_skips
    holes, dense_skips = _limit_cut_density(duration, holes)
    min_skip += dense_skips
    holes, cap_skips = _apply_remove_cap(duration, holes)
    min_skip += cap_skips
    keeps, holes = _keeps_from_holes(duration, holes)
    if not keeps:
        keeps = [(0.0, duration)]
    removed = max(0.0, duration - sum(end - start for start, end in keeps))
    return EditLog(
        duration,
        duration - removed,
        removed,
        _count_cuts(duration, keeps),
        loud,
        phrase,
        payoff,
        min_skip,
        tuple((float(start), float(end)) for start, end in keeps),
        punchline,
        protect,
    )


def expand_hook(
    hook: tuple[float, float],
    words: list[Word],
    duration: float,
) -> tuple[float, float]:
    start = min(max(0.0, duration), max(0.0, float(hook[0])))
    end = min(max(0.0, duration), max(start, float(hook[1])))
    ordered = _ordered_words(words, duration)
    if not ordered:
        return (_frame(start), _frame(end if end > start else min(duration, start + HOOK_SECONDS)))
    original_end = end
    for word in ordered:
        if word.end > start + 1e-4 and word.start < end - 1e-4:
            start = min(start, word.start)
            end = max(end, word.end)
    limit = min(duration, original_end + PHRASE_EXT_MAX)
    for _ in range(16):
        inside = [word for word in ordered if word.start >= start - 1e-3 and word.end <= end + 1e-3]
        if not inside:
            break
        last = max(inside, key=lambda word: word.end)
        if sentence_end(last.word):
            break
        nxt = next((word for word in ordered if word.start >= last.end - 1e-4), None)
        if nxt is None or nxt.start > limit + 1e-3 or nxt.end <= end + 1e-3:
            break
        end = nxt.end
    snapped_start = _frame(max(0.0, start))
    snapped_end = _frame(min(duration, max(end, start)))
    for word in ordered:
        if word.start < snapped_end < word.end:
            snapped_end = min(duration, _frame(word.end + 0.5 / FPS))
        if word.start < snapped_start < word.end:
            snapped_start = max(0.0, _frame(word.start - 0.5 / FPS))
    snapped_end = min(duration, max(snapped_start, snapped_end))
    return (snapped_start, snapped_end)


def _union_ranges(
    keeps: list[tuple[float, float]],
    extra: tuple[float, float],
) -> list[tuple[float, float]]:
    rows = [(float(start), float(end)) for start, end in keeps if end - start > 0.02]
    if extra[1] - extra[0] > 0.02:
        rows.append((float(extra[0]), float(extra[1])))
    if not rows:
        return []
    rows.sort()
    merged = [list(rows[0])]
    for start, end in rows[1:]:
        if start <= merged[-1][1] + 0.03:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def _level_jump_db(
    pcm: np.ndarray | None,
    left_end: float,
    right_start: float,
    sample_rate: int,
) -> float:
    if pcm is None:
        return 0.0
    before = _dbfs(_rms(pcm, left_end - 0.05, left_end, sample_rate))
    after = _dbfs(_rms(pcm, right_start, right_start + 0.05, sample_rate))
    return abs(after - before)


def log_edit(report: EditLog) -> None:
    percent = (100.0 * report.removed / report.source) if report.source else 0.0
    logger.info(
        "edit source=%.3fs kept=%.3fs removed=%.3fs (%.1f%%) cuts=%d loud=%d phrase=%d payoff=%d min-skip=%d",
        report.source,
        report.kept,
        report.removed,
        percent,
        report.cuts,
        report.loud,
        report.phrase,
        report.payoff,
        report.min_skip,
    )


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
            if end - cursor < MIN_SEG and slices and abs(slices[-1].end - cursor) <= 0.04:
                slices[-1] = replace(slices[-1], end=end)
                break
            gap = PUNCH_GAPS[len(slices) % len(PUNCH_GAPS)]
            zoom = PUNCH_ZOOMS[len(slices) % len(PUNCH_ZOOMS)]
            take = min(gap, end - cursor)
            if 0 < end - (cursor + take) < MIN_SEG:
                take = end - cursor
            slices.append(Segment("story", cursor, cursor + take, zoom, False, True))
            cursor += take
    return slices


def _apply_face(segments: list[Segment], face_at: float | None = None) -> list[Segment]:
    full = sum(segment.duration for segment in segments)
    if face_at is None:
        face_at = max(0.0, full - END_CARD_SECONDS)
    face_at = min(full, max(0.0, face_at))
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


def _event_ok(events: list[float], moment: float) -> bool:
    if events and moment - events[-1] < MIN_EVENT_GAP - 1e-3:
        return False
    packed = [item for item in events if moment - item < 10.0 - 1e-3]
    return len(packed) < MAX_EVENTS_10S


def _limit_events(segments: list[Segment]) -> list[Segment]:
    output: list[Segment] = []
    events: list[float] = []
    out_at = 0.0
    for segment in segments:
        if segment.kind != "story":
            output.append(segment)
            out_at += segment.duration
            continue
        prev = output[-1] if output else None
        story_prev = prev is not None and prev.kind == "story"
        continuous = story_prev and prev is not None and abs(prev.end - segment.start) <= 0.04
        jump = story_prev and not continuous
        zoom_change = story_prev and prev is not None and (
            abs(prev.zoom - segment.zoom) > 0.001 or prev.face != segment.face
        )
        if not story_prev:
            events.append(out_at)
            output.append(segment)
        elif jump:
            events.append(out_at)
            output.append(segment)
        elif not zoom_change and prev is not None:
            output[-1] = replace(prev, end=segment.end)
        elif _event_ok(events, out_at):
            events.append(out_at)
            output.append(segment)
        elif prev is not None and (segment.face or segment.zoom < 1.02):
            output[-1] = replace(prev, end=segment.end, zoom=segment.zoom, face=segment.face)
        elif prev is not None:
            output[-1] = replace(prev, end=segment.end)
        else:
            output.append(segment)
        out_at += segment.duration
    return output


def _hold_protect(segments: list[Segment], protect: tuple[float, float] | None) -> list[Segment]:
    if protect is None:
        return segments
    output: list[Segment] = []
    for segment in segments:
        if segment.kind != "story" or segment.face or not _overlaps(segment.start, segment.end, protect):
            output.append(segment)
            continue
        if segment.start < protect[0] - 0.02 and segment.end > protect[0] + 0.02:
            output.append(replace(segment, end=protect[0]))
            output.append(replace(segment, start=protect[0], zoom=1.0, face=False))
        else:
            output.append(replace(segment, zoom=1.0, face=False))
    return output


def _output_of_source(segments: list[Segment], source_t: float, kind: str) -> float | None:
    cursor = 0.0
    found: float | None = None
    for segment in segments:
        if segment.kind == kind and segment.start - 1e-3 <= source_t <= segment.end + 1e-3:
            found = cursor + max(0.0, min(segment.duration, source_t - segment.start))
        cursor += segment.duration
    return found


def _assign_fades(
    segments: list[Segment],
    pcm: np.ndarray | None,
    sample_rate: int,
) -> list[Segment]:
    output: list[Segment] = []
    prev: Segment | None = None
    for segment in segments:
        if segment.kind == "hook" or prev is None or prev.kind in {"hook", "flash"} or segment.kind == "flash":
            fade = XFADE
        elif abs(segment.start - prev.end) <= 1.5 / FPS:
            fade = AUDIO_FADE
        else:
            jump = _level_jump_db(pcm, prev.end, segment.start, sample_rate)
            fade = XFADE_STEP if jump >= STEP_DB else XFADE
        output.append(replace(segment, fade=fade))
        prev = segment
    return output


def build_segments(
    hook: tuple[float, float],
    keeps: list[tuple[float, float]],
    *,
    punchline: tuple[float, float] | None = None,
    protect: tuple[float, float] | None = None,
    pcm: np.ndarray | None = None,
    sample_rate: int = 16000,
) -> list[Segment]:
    start, end = hook
    if end - start < 0.04:
        end = start + min(HOOK_SECONDS, 0.4)
    segments = [Segment("hook", start, end, 1.12, False, False)]
    segments.append(Segment("flash", 0.0, FLASH_SECONDS, 1.0, False, False))
    segments.extend(_story_slices(keeps))
    segments = _limit_events(segments)
    face_at = None
    if punchline is not None:
        moment = _output_of_source(segments, punchline[0], "story")
        if moment is not None:
            face_at = max(0.0, moment - 2.0 / FPS)
    segments = _apply_face(segments, face_at=face_at)
    segments = _hold_protect(segments, protect)
    segments = _limit_events(segments)
    return _assign_fades(segments, pcm, sample_rate)


def plan_edit(
    words: list[Word],
    duration: float,
    energy: list[tuple[float, float]] | None = None,
    pcm: np.ndarray | None = None,
    sample_rate: int = 16000,
) -> EditPlan:
    duration = max(0.0, float(duration))
    report = plan_keeps(words, duration, pcm=pcm, sample_rate=sample_rate)
    hook = expand_hook(pick_hook(words, duration, energy=energy), words, duration)
    hook_len = max(0.0, hook[1] - hook[0])
    floor = duration * (1.0 - MAX_REMOVE_FRAC) if duration > 0 else 0.0
    keeps = fit_length(list(report.keeps), hook_len=hook_len, floor=floor)
    if not keeps and duration > 0:
        keeps = [(max(0.0, duration - min(duration, 3.0)), duration)]
    coverage = _union_ranges(keeps, hook)
    removed = max(0.0, duration - sum(end - start for start, end in coverage))
    logged = EditLog(
        duration,
        duration - removed,
        removed,
        _count_cuts(duration, keeps),
        report.loud,
        report.phrase,
        report.payoff,
        report.min_skip,
        tuple(keeps),
        report.punchline,
        report.protect,
    )
    log_edit(logged)
    return EditPlan(
        hook=hook,
        title=hook_title(words),
        keeps=tuple(keeps),
        segments=tuple(
            build_segments(
                hook,
                keeps,
                punchline=report.punchline,
                protect=report.protect,
                pcm=pcm,
                sample_rate=sample_rate,
            )
        ),
        punchline=report.punchline,
        protect=report.protect,
    )


def with_title(plan: EditPlan, title: str) -> EditPlan:
    return replace(plan, title=title)


def with_hook(plan: EditPlan, start: float, duration: float) -> EditPlan:
    window = min(HOOK_SECONDS, max(0.0, duration - start))
    if window < 0.2:
        window = min(HOOK_SECONDS, max(duration, 0.2))
        start = max(0.0, duration - window)
    hook = (start, start + window)
    return replace(
        plan,
        hook=hook,
        segments=tuple(
            build_segments(hook, list(plan.keeps), punchline=plan.punchline, protect=plan.protect)
        ),
    )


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
