from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from clipmaker.errors import ClipError
from clipmaker.moments import ChatMessage

GQL_URL = "https://gql.twitch.tv/gql"
CLIENT_ID = "kd1unb4b3q4t58fwlpcbzcbnm76a8fp"
HASH = "b70a3591ff0f4e0313d126c6a1502d79a1c02baebb288227c582044aa76adf6a"
HEADERS = {
    "Client-ID": CLIENT_ID,
    "Content-Type": "application/json",
    "User-Agent": "clip-maker-bot",
}


def extract_text(node: dict) -> str:
    message = (node or {}).get("message") or {}
    fragments = message.get("fragments") or []
    if fragments:
        return "".join((fragment.get("text") or "") for fragment in fragments)
    return message.get("body") or ""


def consume_edges(
    edges: list[dict],
    seen: set[str],
    messages: list[ChatMessage],
    start: int,
    end: int,
) -> tuple[int, int | None]:
    new = 0
    last_t: int | None = None
    for edge in edges:
        node = edge.get("node") or {}
        offset = node.get("contentOffsetSeconds")
        if offset is None:
            continue
        stamp = int(offset)
        last_t = stamp if last_t is None else max(last_t, stamp)
        comment_id = node.get("id") or ""
        if comment_id and comment_id in seen:
            continue
        if comment_id:
            seen.add(comment_id)
        if stamp < start or stamp >= end:
            continue
        commenter = node.get("commenter") or {}
        user = commenter.get("displayName") or commenter.get("login") or ""
        messages.append(ChatMessage(stamp, user, extract_text(node)))
        new += 1
    return new, last_t


def walk_chat(
    fetch: Callable[[int], list[dict]],
    start: int,
    end: int,
    max_pages: int = 20000,
    on_offset: Callable[[int], None] | None = None,
) -> list[ChatMessage]:
    seen: set[str] = set()
    messages: list[ChatMessage] = []
    offset = start
    pages = 0
    stall = 0
    empty = 0
    while offset < end and pages < max_pages:
        if on_offset is not None:
            on_offset(offset)
        edges = fetch(int(offset))
        pages += 1
        if not edges:
            empty += 1
            if empty >= 8:
                break
            offset += 15 if empty >= 4 else 5
            continue
        empty = 0
        new, last_t = consume_edges(edges, seen, messages, start, end)
        if last_t is None:
            offset += 1
            continue
        previous = offset
        if new == 0:
            offset = last_t + 1
        elif len(edges) >= 40:
            offset = max(offset + 1, last_t)
        else:
            offset = last_t + 1
        if offset <= previous:
            stall += 1
            offset = previous + 1
            if stall >= 5:
                break
        else:
            stall = 0
    messages.sort(key=lambda item: (item.t, item.user, item.text))
    return messages


def _payload(video_id: str, offset: int) -> list[dict]:
    return [
        {
            "operationName": "VideoCommentsByOffsetOrCursor",
            "variables": {"videoID": str(video_id), "contentOffsetSeconds": int(offset)},
            "extensions": {"persistedQuery": {"version": 1, "sha256Hash": HASH}},
        }
    ]


def _errors(data: object) -> list[dict]:
    if isinstance(data, list):
        found: list[dict] = []
        for item in data:
            if isinstance(item, dict):
                found.extend(item.get("errors") or [])
        return found
    if isinstance(data, dict):
        return list(data.get("errors") or [])
    return []


def download_chat(
    video_id: str,
    start: int,
    end: int,
    pause: float = 0.04,
    on_offset: Callable[[int], None] | None = None,
) -> list[ChatMessage]:
    def fetch(offset: int) -> list[dict]:
        last_error = "чат недоступен"
        for attempt in range(6):
            try:
                response = httpx.post(
                    GQL_URL,
                    headers=HEADERS,
                    json=_payload(video_id, offset),
                    timeout=30,
                )
            except httpx.HTTPError as exc:
                last_error = str(exc)
                time.sleep(1 + attempt)
                continue
            if response.status_code == 429:
                time.sleep(2**attempt)
                continue
            if response.status_code >= 400:
                last_error = f"чат {response.status_code}"
                time.sleep(1 + attempt)
                continue
            data = response.json()
            errors = _errors(data)
            if errors:
                text = str(errors)
                if "Integrity" in text or "integrity" in text:
                    raise ClipError("чат недоступен")
                last_error = "чат недоступен"
                time.sleep(1 + attempt)
                continue
            item = data[0] if isinstance(data, list) and data else data
            video = ((item or {}).get("data") or {}).get("video") if isinstance(item, dict) else None
            if video is None:
                raise ClipError("чат недоступен")
            comments = video.get("comments") or {}
            if pause:
                time.sleep(pause)
            return list(comments.get("edges") or [])
        raise ClipError(last_error)

    return walk_chat(fetch, start, end, on_offset=on_offset)


def chat_cache_path(data_dir: Path, video_id: str) -> Path:
    safe = re.sub(r"[^0-9A-Za-z_-]", "", str(video_id)) or "vod"
    return Path(data_dir) / "cache" / safe / "chat.json"


def read_cached_chat(path: Path) -> list[ChatMessage] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    rows = data.get("messages") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return None
    messages: list[ChatMessage] = []
    for row in rows:
        if not isinstance(row, dict) or "t" not in row:
            return None
        try:
            stamp = int(row["t"])
        except (TypeError, ValueError):
            return None
        messages.append(ChatMessage(stamp, str(row.get("user") or ""), str(row.get("text") or "")))
    return messages


def write_cached_chat(path: Path, video_id: str, messages: list[ChatMessage]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "video_id": str(video_id),
        "messages": [{"t": item.t, "user": item.user, "text": item.text} for item in messages],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def load_chat(
    video_id: str,
    duration: float,
    data_dir: Path,
    on_offset: Callable[[int], None] | None = None,
) -> list[ChatMessage]:
    path = chat_cache_path(data_dir, video_id)
    cached = read_cached_chat(path)
    if cached is not None:
        if on_offset is not None:
            on_offset(int(max(0, duration)))
        return cached
    messages = download_chat(video_id, 0, max(1, int(duration) + 1), on_offset=on_offset)
    try:
        write_cached_chat(path, video_id, messages)
    except OSError:
        pass
    return messages
