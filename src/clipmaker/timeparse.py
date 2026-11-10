from __future__ import annotations

import re
from dataclasses import dataclass

_PART = r"\d{1,3}(?::\d{1,2}){0,2}(?:[.,]\d{1,3})?"
_RANGE_ANY = re.compile(
    rf"(?P<a>{_PART})\s*(?P<a_h>ч)?\s*[-–—]\s*(?P<b>{_PART})\s*(?P<b_h>ч)?",
    re.IGNORECASE,
)
URL_RE = re.compile(
    r"(?:https?://)?(?:www\.)?twitch\.tv/videos/(?P<id>\d+)",
    re.IGNORECASE,
)
FLAG_RE = re.compile(
    r"без оверлея|без подписки|\+оверлей|-оверлей|с оверлеем|с подпиской|"
    r"\+overlay|-overlay|\+sub|-sub|без вебки|no webcam|\bnocam\b",
    re.IGNORECASE,
)
CROP_RANGE_RE = re.compile(
    r"x?\s*=?\s*(?P<x1>\d+)\s*\.\.\s*(?P<x2>\d+)\s*[, ]\s*"
    r"y?\s*=?\s*(?P<y1>\d+)\s*\.\.\s*(?P<y2>\d+)",
    re.IGNORECASE,
)
CROP_NAMED_RE = re.compile(
    r"x\s*=\s*(?P<x>\d+)\s+y\s*=\s*(?P<y>\d+)\s+w\s*=\s*(?P<w>\d+)\s+h\s*=\s*(?P<h>\d+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TimeRange:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class ParsedMessage:
    url: str | None
    vod_id: str | None
    ranges: tuple[TimeRange, ...]
    overlay: bool | None
    no_webcam: bool


def parse_timestamp(token: str) -> float:
    text = token.strip().replace(",", ".")
    parts = text.split(":")
    if len(parts) not in {2, 3}:
        raise ValueError(token)
    try:
        if len(parts) == 2:
            minutes = int(parts[0])
            seconds = float(parts[1])
            if minutes < 0 or seconds < 0 or seconds >= 60:
                raise ValueError(token)
            return minutes * 60 + seconds
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])
    except ValueError as exc:
        raise ValueError(token) from exc
    if hours < 0 or minutes < 0 or minutes >= 60 or seconds < 0 or seconds >= 60:
        raise ValueError(token)
    return hours * 3600 + minutes * 60 + seconds


def format_ts(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def format_hms(seconds: float) -> str:
    total = int(round(max(0.0, seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def normalize_vod_url(vod_id: str) -> str:
    return f"https://www.twitch.tv/videos/{vod_id}"


def numeric_vod_id(raw: str) -> str:
    text = raw.strip()
    if text.startswith(("v", "V")) and text[1:].isdigit():
        return text[1:]
    digits = re.sub(r"\D", "", text)
    return digits or text


def extract_flags(text: str) -> tuple[str, bool | None, bool]:
    overlay: bool | None = None
    no_webcam = False

    def replace(match: re.Match[str]) -> str:
        nonlocal overlay, no_webcam
        token = match.group(0).lower()
        if token in {"без вебки", "no webcam", "nocam"}:
            no_webcam = True
        elif token.startswith("-") or token.startswith("без"):
            overlay = False
        else:
            overlay = True
        return " "

    cleaned = FLAG_RE.sub(replace, text)
    return cleaned, overlay, no_webcam


def parse_message(text: str) -> ParsedMessage:
    cleaned, overlay, no_webcam = extract_flags(text or "")
    url_match = URL_RE.search(cleaned)
    vod_id = url_match.group("id") if url_match else None
    url = normalize_vod_url(vod_id) if vod_id else None
    return ParsedMessage(url, vod_id, tuple(_parse_ranges(cleaned)), overlay, no_webcam)


def clamp_ranges(ranges: tuple[TimeRange, ...] | list[TimeRange], duration: float) -> tuple[TimeRange, ...]:
    clamped: list[TimeRange] = []
    for item in ranges:
        start = max(0.0, item.start)
        end = item.end
        if duration > 0 and start >= duration:
            raise ValueError("past end")
        if duration > 0:
            end = min(end, duration)
        if end <= start:
            raise ValueError("range order")
        clamped.append(TimeRange(start, end))
    return tuple(clamped)


def split_request(
    ranges: tuple[TimeRange, ...] | list[TimeRange],
    limit: float,
) -> tuple[tuple[TimeRange, ...], tuple[TimeRange, ...]]:
    clips: list[TimeRange] = []
    windows: list[TimeRange] = []
    for item in ranges:
        if item.duration <= limit:
            clips.append(item)
        else:
            windows.append(item)
    return tuple(clips), tuple(windows)


def _parse_ranges(text: str) -> list[TimeRange]:
    ranges: list[TimeRange] = []
    for match in _RANGE_ANY.finditer(text):
        raw_a = match.group("a")
        raw_b = match.group("b")
        marked = bool(match.group("a_h") or match.group("b_h"))
        if marked or _is_bare(raw_a) or _is_bare(raw_b):
            start = _parse_hour_side(raw_a)
            end = _parse_hour_side(raw_b)
        else:
            start = parse_timestamp(raw_a)
            end = parse_timestamp(raw_b)
        if end <= start:
            raise ValueError("range order")
        ranges.append(TimeRange(start, end))
    return ranges


def _is_bare(token: str) -> bool:
    return re.fullmatch(r"\d{1,3}", token) is not None


def _parse_hour_side(token: str) -> float:
    text = token.strip().replace(",", ".")
    if _is_bare(text):
        return int(text) * 3600
    parts = text.split(":")
    if len(parts) == 2:
        try:
            hours = int(parts[0])
            minutes = int(parts[1])
        except ValueError as exc:
            raise ValueError(token) from exc
        if hours < 0 or minutes < 0 or minutes >= 60:
            raise ValueError(token)
        return hours * 3600 + minutes * 60
    return parse_timestamp(text)


def parse_crop_spec(text: str) -> tuple[int, int, int, int]:
    raw = (text or "").strip()
    ranged = CROP_RANGE_RE.search(raw)
    if ranged:
        x1 = int(ranged.group("x1"))
        x2 = int(ranged.group("x2"))
        y1 = int(ranged.group("y1"))
        y2 = int(ranged.group("y2"))
        x, y = min(x1, x2), min(y1, y2)
        return _crop_tuple(x, y, abs(x2 - x1), abs(y2 - y1))
    named = CROP_NAMED_RE.search(raw)
    if named:
        return _crop_tuple(int(named.group("x")), int(named.group("y")), int(named.group("w")), int(named.group("h")))
    numbers = _crop_numbers(raw)
    if len(numbers) < 4:
        raise ValueError("crop")
    return _crop_tuple(numbers[0], numbers[1], numbers[2], numbers[3])


def _crop_tuple(x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    if w <= 0 or h <= 0:
        raise ValueError("crop")
    return x, y, w, h


def _crop_numbers(raw: str) -> list[int]:
    text = raw.replace("×", " ").replace("✕", " ").replace("＊", " ")
    text = text.replace(",", " ").replace(";", " ").replace("|", " ")
    text = re.sub(r"(?<=\d)\s*[xXхХ]\s*(?=\d)", " ", text)
    return [int(item) for item in re.findall(r"\d+", text)]


def split_crop_args(args: str) -> tuple[str | None, str]:
    parts = (args or "").strip().split(maxsplit=1)
    if not parts:
        raise ValueError("crop")
    first = parts[0]
    if re.match(r"^[A-Za-z_]", first) and not re.match(r"^[xywhXYWH]=", first):
        if len(parts) == 1:
            raise ValueError("crop")
        return first, parts[1]
    return None, args.strip()
