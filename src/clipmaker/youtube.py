from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from clipmaker.errors import ClipError
from clipmaker.timeparse import format_hms

UPLOAD_SCOPE = "https://www.googleapis.com/auth/youtube.upload"
TITLE_LIMIT = 100
SHORTS_TAG = "#shorts"
YOUTUBE_STAGES: tuple[tuple[str, str], ...] = (
    ("queue", "⏳ в очереди"),
    ("upload", "📤 загрузка"),
)
CATEGORY_GAMING = "20"


@dataclass(frozen=True)
class StoredClip:
    message_id: int
    path: str
    channel: str
    start: float
    end: float
    vod_id: str
    title: str = ""


@dataclass(frozen=True)
class YoutubeAction:
    kind: str
    message_id: int


@dataclass
class YoutubeDraft:
    message_id: int | None = None
    title: str = ""
    awaiting_title: bool = False


class ClipStore:
    def __init__(self, index_path: Path, directory: Path) -> None:
        self.index_path = index_path
        self.directory = directory
        self._items: dict[int, StoredClip] = {}
        self._load()

    def remember(
        self,
        message_id: int,
        source: Path,
        channel: str,
        start: float,
        end: float,
        vod_id: str,
        title: str = "",
    ) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        dest = self.directory / f"{message_id}.mp4"
        shutil.move(str(source), dest)
        self._items[message_id] = StoredClip(message_id, str(dest), channel, start, end, vod_id, title)
        self._save()
        return dest

    def get(self, message_id: int) -> StoredClip | None:
        return self._items.get(message_id)

    def forget(self, message_id: int) -> None:
        item = self._items.pop(message_id, None)
        self._save()
        if item is not None:
            Path(item.path).unlink(missing_ok=True)

    def _load(self) -> None:
        if not self.index_path.is_file():
            return
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeError):
            return
        if not isinstance(data, dict):
            return
        for key, row in data.items():
            if not isinstance(row, dict):
                continue
            try:
                message_id = int(key)
                self._items[message_id] = StoredClip(
                    message_id,
                    str(row.get("path") or ""),
                    str(row.get("channel") or ""),
                    float(row.get("start") or 0),
                    float(row.get("end") or 0),
                    str(row.get("vod_id") or ""),
                    str(row.get("title") or ""),
                )
            except (TypeError, ValueError):
                continue

    def _save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            str(item.message_id): {
                "path": item.path,
                "channel": item.channel,
                "start": item.start,
                "end": item.end,
                "vod_id": item.vod_id,
                "title": item.title,
            }
            for item in self._items.values()
        }
        temporary = self.index_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temporary.replace(self.index_path)


def ask_button() -> tuple[str, str]:
    return ("📤 На YouTube", "yt:ask")


def confirm_buttons(message_id: int) -> list[tuple[str, str]]:
    return [
        ("Загрузить", f"yt:go:{message_id}"),
        ("Изменить название", f"yt:edit:{message_id}"),
        ("Отмена", f"yt:no:{message_id}"),
    ]


def parse_youtube_callback(data: str, button_message_id: int) -> YoutubeAction | None:
    parts = (data or "").split(":")
    if len(parts) < 2 or parts[0] != "yt":
        return None
    if parts[1] == "ask" and len(parts) == 2:
        return YoutubeAction("ask", button_message_id)
    if len(parts) != 3 or parts[1] not in {"go", "edit", "no"}:
        return None
    try:
        message_id = int(parts[2])
    except ValueError:
        return None
    kind = {"go": "go", "edit": "edit", "no": "cancel"}[parts[1]]
    return YoutubeAction(kind, message_id)


def clip_title(channel: str, start: float, end: float, vod_id: str = "") -> str:
    clock = f"{format_hms(start)}–{format_hms(end)}"
    hint = f"{clock} · {vod_id}" if vod_id else clock
    head = " ".join(part for part in (channel.strip(), hint) if part)
    return fit_title(head)


def fit_title(text: str) -> str:
    raw = " ".join((text or "").replace("<", " ").replace(">", " ").split())
    if raw.casefold().endswith(SHORTS_TAG):
        raw = raw[: -len(SHORTS_TAG)].rstrip()
    suffix = f" {SHORTS_TAG}"
    room = TITLE_LIMIT - len(suffix)
    if len(raw) > room:
        raw = raw[: max(0, room - 1)].rstrip() + "…"
    if not raw:
        return SHORTS_TAG
    return (raw + suffix)[:TITLE_LIMIT]


def accept_title(text: str) -> str:
    if not (text or "").strip():
        raise ValueError("empty")
    return fit_title(text)


def open_draft(clip: StoredClip) -> tuple[YoutubeDraft, str]:
    if not Path(clip.path).is_file():
        raise FileNotFoundError(clip.path)
    if clip.title.strip():
        title = fit_title(clip.title)
    else:
        title = clip_title(clip.channel, clip.start, clip.end, clip.vod_id)
    return YoutubeDraft(clip.message_id, title, False), title


def apply_callback(
    action: YoutubeAction,
    draft: YoutubeDraft,
    clip: StoredClip | None,
) -> tuple[YoutubeDraft, str, str]:
    if action.kind == "ask":
        if clip is None or not Path(clip.path).is_file():
            return draft, "missing", ""
        opened, title = open_draft(clip)
        return opened, "prompt", title
    if draft.message_id != action.message_id:
        return draft, "stale", ""
    if action.kind == "cancel":
        return YoutubeDraft(), "cancel", ""
    if action.kind == "edit":
        return YoutubeDraft(draft.message_id, draft.title, True), "rename", ""
    if action.kind == "go":
        if clip is None or not Path(clip.path).is_file():
            return draft, "missing", ""
        return YoutubeDraft(), "upload", draft.title
    return draft, "stale", ""


def upload_body(title: str, privacy: str, description: str = "", tags: list[str] | None = None) -> dict:
    snippet: dict[str, object] = {"title": title, "categoryId": CATEGORY_GAMING}
    if description:
        snippet["description"] = description
    if tags:
        snippet["tags"] = list(tags)
    return {
        "snippet": snippet,
        "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False},
    }


def shorts_link(video_id: str) -> str:
    return f"https://youtube.com/shorts/{video_id}"


def studio_link(video_id: str) -> str:
    return f"https://studio.youtube.com/video/{video_id}/edit"


def connected(token_path: Path) -> bool:
    if not token_path.is_file():
        return False
    try:
        data = json.loads(token_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return False
    return bool(isinstance(data, dict) and (data.get("refresh_token") or data.get("token")))


def save_token(path: Path, credentials: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(credentials.to_json(), encoding="utf-8")
    os.chmod(path, 0o600)


def load_credentials(token_path: Path):
    from google.auth.exceptions import RefreshError
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    if not token_path.is_file():
        raise ClipError("Нет входа в YouTube 🔑")
    creds = Credentials.from_authorized_user_file(str(token_path), [UPLOAD_SCOPE])
    if creds.valid:
        return creds
    if creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except RefreshError as exc:
            raise ClipError("Вход YouTube протух 🔑") from exc
        save_token(token_path, creds)
        return creds
    raise ClipError("Нет входа в YouTube 🔑")


def run_resumable(request, on_progress) -> str:
    response = None
    while response is None:
        status, response = request.next_chunk()
        if status is not None and on_progress is not None:
            on_progress(float(status.progress()) * 100.0)
    video_id = str((response or {}).get("id") or "")
    if not video_id:
        raise ClipError("YouTube не вернул id 🤷")
    return video_id


def upload_video(
    path: Path,
    title: str,
    privacy: str,
    credentials,
    on_progress=None,
    service=None,
    description: str = "",
    tags: list[str] | None = None,
) -> str:
    from googleapiclient.http import MediaFileUpload

    if service is None:
        from googleapiclient.discovery import build

        service = build("youtube", "v3", credentials=credentials, cache_discovery=False)
    media = MediaFileUpload(str(path), mimetype="video/mp4", chunksize=4 * 1024 * 1024, resumable=True)
    body = upload_body(title, privacy, description, tags)
    request = service.videos().insert(part="snippet,status", body=body, media_body=media)
    return run_resumable(request, on_progress)


def run_installed_auth(secrets: Path, token: Path) -> None:
    from google_auth_oauthlib.flow import InstalledAppFlow

    if not secrets.is_file():
        raise ClipError(f"нет {secrets}")
    flow = InstalledAppFlow.from_client_secrets_file(str(secrets), [UPLOAD_SCOPE])
    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")
    save_token(token, creds)


def youtube_error(exc: BaseException) -> str:
    from clipmaker.errors import public_error

    if isinstance(exc, ClipError):
        return public_error(exc)
    content = getattr(exc, "content", None)
    if isinstance(content, bytes):
        try:
            payload = json.loads(content.decode())
            message = str(payload["error"]["message"])
        except (UnicodeError, json.JSONDecodeError, KeyError, TypeError, IndexError):
            message = ""
        if message:
            return public_error(ClipError(message))
    return public_error(exc)
