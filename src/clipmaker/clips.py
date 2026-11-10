from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx

from clipmaker.chat import GQL_URL, HEADERS
from clipmaker.errors import ClipError

CLIPS_QUERY = """
query($id: ID!, $after: Cursor) {
  video(id: $id) {
    clips(first: 50, after: $after) {
      edges {
        cursor
        node { viewCount durationSeconds videoOffsetSeconds }
      }
      pageInfo { hasNextPage }
    }
  }
}
"""


@dataclass(frozen=True)
class ViewerClip:
    offset: float
    duration: float
    views: int


def clip_from_node(node: dict) -> ViewerClip | None:
    offset = node.get("videoOffsetSeconds")
    if offset is None:
        return None
    try:
        start = float(offset)
        duration = float(node.get("durationSeconds") or 0)
        views = int(node.get("viewCount") or 0)
    except (TypeError, ValueError):
        return None
    if start < 0:
        return None
    if duration <= 0:
        duration = 30.0
    return ViewerClip(start, duration, max(0, views))


def walk_clips(
    fetch: Callable[[str | None], dict | None],
    max_pages: int = 40,
    on_page: Callable[[int], None] | None = None,
) -> list[ViewerClip]:
    cursor: str | None = None
    seen: set[str] = set()
    found: list[ViewerClip] = []
    for page in range(max_pages):
        if on_page is not None:
            on_page(page + 1)
        payload = fetch(cursor)
        if not payload:
            break
        edges = list(payload.get("edges") or [])
        info = payload.get("pageInfo") or {}
        last: str | None = None
        for edge in edges:
            if not isinstance(edge, dict):
                continue
            clip = clip_from_node(edge.get("node") or {})
            if clip is not None:
                found.append(clip)
            raw = edge.get("cursor")
            if isinstance(raw, str) and raw:
                last = raw
        if not info.get("hasNextPage") or not last or last in seen:
            break
        seen.add(last)
        cursor = last
    return found


def download_clips(
    video_id: str,
    on_page: Callable[[int], None] | None = None,
    pause: float = 0.04,
    max_pages: int = 40,
) -> list[ViewerClip]:
    def fetch(cursor: str | None) -> dict | None:
        last_error = "клипы недоступны"
        body = {
            "query": CLIPS_QUERY,
            "variables": {"id": str(video_id), "after": cursor},
        }
        for attempt in range(6):
            try:
                response = httpx.post(GQL_URL, headers=HEADERS, json=body, timeout=30)
            except httpx.HTTPError as exc:
                last_error = str(exc)
                time.sleep(1 + attempt)
                continue
            if response.status_code == 429:
                time.sleep(2**attempt)
                continue
            if response.status_code >= 400:
                last_error = f"клипы {response.status_code}"
                time.sleep(1 + attempt)
                continue
            data = response.json()
            if not isinstance(data, dict):
                raise ClipError("клипы недоступны")
            errors = data.get("errors") or []
            if errors:
                last_error = "клипы недоступны"
                time.sleep(1 + attempt)
                continue
            video = (data.get("data") or {}).get("video")
            if video is None:
                raise ClipError("клипы недоступны")
            if pause:
                time.sleep(pause)
            return video.get("clips") or {}
        raise ClipError(last_error)

    return walk_clips(fetch, max_pages=max_pages, on_page=on_page)
