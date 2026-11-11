from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urljoin

from clipmaker.errors import ClipError

_EXTINF = re.compile(r"#EXTINF:([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_BYTERANGE = re.compile(r"#EXT-X-BYTERANGE:(\d+)(?:@(\d+))?", re.IGNORECASE)
_MAP_URI = re.compile(r'URI="([^"]+)"', re.IGNORECASE)
_STREAM = re.compile(r"#EXT-X-STREAM-INF:([^\n]*)", re.IGNORECASE)
_AUDIO_URI = re.compile(r'#EXT-X-MEDIA:[^\n]*TYPE=AUDIO[^\n]*URI="([^"]+)"', re.IGNORECASE)
_ATTR = re.compile(r'([A-Z0-9-]+)=("[^"]*"|[^,]*)', re.IGNORECASE)
_RESOLUTION = re.compile(r"(\d+)x(\d+)")


@dataclass(frozen=True)
class Segment:
    url: str
    duration: float
    start: float
    byterange: tuple[int, int] | None = None


@dataclass(frozen=True)
class MediaPlaylist:
    segments: tuple[Segment, ...]
    init_url: str | None = None


@dataclass(frozen=True)
class Variant:
    url: str
    bandwidth: int
    height: int


@dataclass(frozen=True)
class MasterPlaylist:
    variants: tuple[Variant, ...]
    audio_url: str | None = None


@dataclass(frozen=True)
class SegmentSpan:
    segments: tuple[Segment, ...]
    init_url: str | None
    origin: float

    @property
    def covered_end(self) -> float:
        last = self.segments[-1]
        return last.start + last.duration


def parse_playlist(text: str, base_url: str) -> MediaPlaylist | MasterPlaylist:
    body = (text or "").lstrip("\ufeff")
    if not body.lstrip().startswith("#EXTM3U"):
        raise ClipError("сегмент не скачался")
    if "#EXT-X-STREAM-INF" in body.upper() or "#EXT-X-MEDIA:" in body.upper() and "#EXTINF:" not in body.upper():
        return _parse_master(body, base_url)
    return _parse_media(body, base_url)


def select_segments(playlist: MediaPlaylist, start: float, end: float) -> SegmentSpan:
    if end <= start:
        raise ClipError("пустой диапазон")
    chosen = [
        segment
        for segment in playlist.segments
        if segment.start < end and segment.start + segment.duration > start
    ]
    if not chosen:
        raise ClipError("сегмент не скачался")
    return SegmentSpan(tuple(chosen), playlist.init_url, chosen[0].start)


def choose_variant(playlist: MasterPlaylist, max_height: int = 1080) -> str:
    if not playlist.variants:
        if playlist.audio_url:
            return playlist.audio_url
        raise ClipError("сегмент не скачался")
    capped = [item for item in playlist.variants if 0 < item.height <= max_height]
    pool = capped or [item for item in playlist.variants if item.height <= 0] or list(playlist.variants)
    if not capped and any(item.height > max_height for item in playlist.variants):
        pool = sorted(playlist.variants, key=lambda item: (item.height if item.height else 10**9, -item.bandwidth))[:1]
    best = max(pool, key=lambda item: (item.bandwidth, item.height))
    return best.url


def _parse_media(text: str, base_url: str) -> MediaPlaylist:
    init_url = None
    pending_duration: float | None = None
    pending_range: tuple[int, int] | None = None
    cursor = 0.0
    segments: list[Segment] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        upper = line.upper()
        if upper.startswith("#EXT-X-MAP:"):
            match = _MAP_URI.search(line)
            if match:
                init_url = urljoin(base_url, match.group(1))
            continue
        if upper.startswith("#EXTINF:"):
            match = _EXTINF.match(line)
            if match:
                pending_duration = float(match.group(1))
            continue
        if upper.startswith("#EXT-X-BYTERANGE:"):
            match = _BYTERANGE.match(line)
            if match:
                length = int(match.group(1))
                offset = int(match.group(2)) if match.group(2) else 0
                pending_range = (length, offset)
            continue
        if line.startswith("#"):
            continue
        if pending_duration is None:
            continue
        segments.append(
            Segment(
                url=urljoin(base_url, line),
                duration=pending_duration,
                start=cursor,
                byterange=pending_range,
            )
        )
        cursor += pending_duration
        pending_duration = None
        pending_range = None
    if not segments:
        raise ClipError("сегмент не скачался")
    return MediaPlaylist(tuple(segments), init_url)


def _parse_master(text: str, base_url: str) -> MasterPlaylist:
    audio_url = None
    audio = _AUDIO_URI.search(text)
    if audio:
        audio_url = urljoin(base_url, audio.group(1))
    variants: list[Variant] = []
    pending: dict[str, str] | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.upper().startswith("#EXT-X-STREAM-INF:"):
            pending = _attrs(line.split(":", 1)[1])
            continue
        if line.startswith("#") or pending is None:
            continue
        bandwidth = int(pending.get("BANDWIDTH") or 0)
        height = 0
        resolution = pending.get("RESOLUTION") or ""
        match = _RESOLUTION.search(resolution)
        if match:
            height = int(match.group(2))
        variants.append(Variant(urljoin(base_url, line), bandwidth, height))
        pending = None
    if not variants and not audio_url:
        raise ClipError("сегмент не скачался")
    return MasterPlaylist(tuple(variants), audio_url)


def _attrs(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for key, value in _ATTR.findall(text):
        found[key.upper()] = value.strip().strip('"')
    return found
