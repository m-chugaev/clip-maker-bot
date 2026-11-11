import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from clipmaker import text
from clipmaker.bot import BotApp
from clipmaker.config import load_settings
from clipmaker.errors import ClipError
from clipmaker.progress import format_status
from clipmaker.youtube import (
    TITLE_LIMIT,
    UPLOAD_SCOPE,
    YOUTUBE_STAGES,
    ClipStore,
    StoredClip,
    YoutubeDraft,
    accept_title,
    apply_callback,
    ask_button,
    clip_title,
    confirm_buttons,
    connected,
    fit_title,
    load_credentials,
    parse_youtube_callback,
    run_resumable,
    save_token,
    shorts_link,
    studio_link,
    upload_body,
    upload_video,
    youtube_error,
)


def test_title_fits_and_ends_with_shorts():
    title = clip_title("kate", 90, 120, "2922492005")
    assert title == "kate 1:30–2:00 · 2922492005 #shorts"
    assert len(title) <= TITLE_LIMIT
    assert title.endswith(" #shorts")
    long = clip_title("к" * 80, 0, 30, "12345678901234567890")
    assert len(long) <= TITLE_LIMIT
    assert long.endswith(" #shorts")
    assert "…" in long
    assert fit_title("мой клип #Shorts") == "мой клип #shorts"
    assert accept_title("  свой заголовок  ") == "свой заголовок #shorts"
    with pytest.raises(ValueError):
        accept_title("   ")


def test_callback_flow_and_missing_file(tmp_path: Path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"mp4")
    clip = StoredClip(9, str(path), "kate", 90, 120, "15")
    ask = parse_youtube_callback("yt:ask", 9)
    assert ask is not None and ask.kind == "ask" and ask.message_id == 9
    draft, event, title = apply_callback(ask, YoutubeDraft(), clip)
    assert event == "prompt"
    assert draft.message_id == 9
    assert title.endswith("#shorts")
    buttons = confirm_buttons(9)
    assert buttons[0] == ("Загрузить", "yt:go:9")
    assert buttons[1] == ("Изменить название", "yt:edit:9")
    assert buttons[2] == ("Отмена", "yt:no:9")
    assert ask_button() == ("📤 На YouTube", "yt:ask")
    assert all(len(data.encode()) <= 64 for _label, data in buttons)
    renamed, event, _payload = apply_callback(parse_youtube_callback("yt:edit:9", 4), draft, clip)
    assert event == "rename" and renamed.awaiting_title
    ready = YoutubeDraft(9, accept_title("свой заголовок"), False)
    cleared, event, payload = apply_callback(parse_youtube_callback("yt:go:9", 4), ready, clip)
    assert event == "upload" and payload == "свой заголовок #shorts" and cleared.message_id is None
    cancelled, event, _payload = apply_callback(parse_youtube_callback("yt:no:9", 4), ready, clip)
    assert event == "cancel" and cancelled.message_id is None
    stale, event, _payload = apply_callback(parse_youtube_callback("yt:go:3", 4), ready, clip)
    assert event == "stale" and stale.message_id == 9
    path.unlink()
    _draft, event, _payload = apply_callback(parse_youtube_callback("yt:ask", 9), YoutubeDraft(), clip)
    assert event == "missing"
    assert parse_youtube_callback("crop:ok", 1) is None
    assert parse_youtube_callback("yt:go:nope", 1) is None


def test_clip_store_keeps_file_until_forget(tmp_path: Path):
    source = tmp_path / "render.mp4"
    source.write_bytes(b"video")
    store = ClipStore(tmp_path / "youtube_clips.json", tmp_path / "clips")
    dest = store.remember(7, source, "kate", 90, 120, "15")
    assert dest == tmp_path / "clips" / "7.mp4"
    assert dest.read_bytes() == b"video"
    assert not source.exists()
    again = ClipStore(tmp_path / "youtube_clips.json", tmp_path / "clips")
    kept = again.get(7)
    assert kept is not None and kept.channel == "kate" and kept.vod_id == "15"
    again.forget(7)
    assert not dest.exists()
    assert again.get(7) is None


def test_upload_insert_is_resumable_and_private(tmp_path: Path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x" * 32)

    class Status:
        def __init__(self, value: float) -> None:
            self._value = value

        def progress(self) -> float:
            return self._value

    class Request:
        def __init__(self) -> None:
            self.calls = 0

        def next_chunk(self):
            self.calls += 1
            if self.calls == 1:
                return Status(0.4), None
            return Status(1.0), {"id": "abc123"}

    class Videos:
        def __init__(self) -> None:
            self.kwargs = None
            self.request = Request()

        def insert(self, **kwargs):
            self.kwargs = kwargs
            return self.request

    class Service:
        def __init__(self) -> None:
            self._videos = Videos()

        def videos(self):
            return self._videos

    service = Service()
    seen: list[float] = []
    video_id = upload_video(
        path,
        "kate 1:30 #shorts",
        "private",
        object(),
        on_progress=seen.append,
        service=service,
    )
    assert video_id == "abc123"
    assert seen == [40.0, 100.0]
    kwargs = service._videos.kwargs
    assert kwargs["part"] == "snippet,status"
    assert kwargs["body"] == upload_body("kate 1:30 #shorts", "private")
    assert kwargs["body"]["snippet"]["categoryId"] == "20"
    assert kwargs["body"]["status"]["selfDeclaredMadeForKids"] is False
    assert kwargs["media_body"].resumable() is True
    assert kwargs["media_body"].mimetype() == "video/mp4"
    assert shorts_link("abc123") == "https://youtube.com/shorts/abc123"
    assert studio_link("abc123") == "https://studio.youtube.com/video/abc123/edit"


def test_resumable_requires_video_id():
    class Request:
        def next_chunk(self):
            return None, {}

    with pytest.raises(ClipError):
        run_resumable(Request(), None)


def test_youtube_error_uses_api_message():
    class Httpish(Exception):
        def __init__(self) -> None:
            super().__init__("long html")
            self.content = json.dumps({"error": {"message": "quotaExceeded"}}).encode()

    assert youtube_error(Httpish()) == "quotaExceeded"
    assert youtube_error(ClipError("файла уже нет")) == "файла уже нет"


def test_status_bar_for_upload():
    body = format_status(
        index=1,
        total=1,
        channel="kate",
        start="1:30",
        end="2:00",
        elapsed=3,
        stage="upload",
        percent=45,
        title="YouTube",
        stages=YOUTUBE_STAGES,
        percent_keys=frozenset({"upload"}),
    )
    assert "YouTube" in body
    assert "✅ ⏳ в очереди" in body
    assert "<b>📤 загрузка" in body
    assert "45%" in body


class _User:
    id = 5


class _Chat:
    id = 7


class _Message:
    def __init__(self, message_id: int = 9, body: str = "") -> None:
        self.message_id = message_id
        self.text = body
        self.from_user = _User()
        self.chat = _Chat()
        self.sent: list[tuple[str, object]] = []

    async def answer(self, body: str, reply_markup=None) -> None:
        self.sent.append((body, reply_markup))


class _Query:
    def __init__(self, data: str, message: _Message) -> None:
        self.data = data
        self.message = message
        self.from_user = message.from_user

    async def answer(self, body: str | None = None) -> None:
        return None


class _Bot:
    async def send_message(self, *args, **kwargs):
        raise RuntimeError("status off")


def test_bot_youtube_callbacks_and_command(tmp_path: Path):
    settings = load_settings({"BOT_TOKEN": "t", "ALLOWED_USER_IDS": "5"}, root=tmp_path)
    app = BotApp(settings, _Bot(), "ffmpeg")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    app.clips.remember(9, source, "kate", 90, 120, "15")

    async def run() -> None:
        message = _Message()
        await app.on_youtube(message)
        assert message.sent[-1][0] == text.YT_NOT_CONFIGURED
        settings.youtube_client_secrets.parent.mkdir(parents=True, exist_ok=True)
        settings.youtube_client_secrets.write_text("{}", encoding="utf-8")
        await app.on_youtube(message)
        assert message.sent[-1][0] == text.YT_NO_LOGIN
        settings.youtube_token_path.write_text(json.dumps({"refresh_token": "r"}), encoding="utf-8")
        await app.on_youtube(message)
        assert message.sent[-1][0] == text.YT_CONNECTED

        video = _Message(9)
        await app.on_youtube_button(_Query("yt:ask", video))
        title, markup = video.sent[-1]
        assert title.endswith("#shorts") and "kate" in title
        labels = [button.text for row in markup.inline_keyboard for button in row]
        assert labels == ["Загрузить", "Изменить название", "Отмена"]

        prompt = _Message(4)
        await app.on_youtube_button(_Query("yt:edit:9", prompt))
        assert prompt.sent[-1][0] == text.YT_NEED_TITLE
        assert app.sessions[5].awaiting == "yt-title"
        renamed = _Message(body="8-13")
        await app.on_text(renamed)
        assert renamed.sent[-1][0] == "8-13 #shorts"
        assert app.sessions[5].awaiting is None

        await app.on_youtube_button(_Query("yt:go:9", _Message(4)))
        assert 9 in app._yt_busy
        assert app.queue._queue.qsize() == 1

        missing = _Message(99)
        await app.on_youtube_button(_Query("yt:ask", missing))
        assert missing.sent[-1][0] == text.YT_MISSING

    asyncio.run(run())


def test_token_is_private_and_loads_without_refresh(tmp_path: Path):
    from google.oauth2.credentials import Credentials

    creds = Credentials(
        token="access-token",
        refresh_token="refresh-token",
        token_uri="https://oauth2.googleapis.com/token",
        client_id="client",
        client_secret="secret",
        scopes=[UPLOAD_SCOPE],
    )
    creds.expiry = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=1)
    path = tmp_path / "youtube_token.json"
    save_token(path, creds)
    assert path.stat().st_mode & 0o777 == 0o600
    assert connected(path)
    loaded = load_credentials(path)
    assert loaded.token == "access-token"
    assert loaded.refresh_token == "refresh-token"
    assert not connected(tmp_path / "missing.json")
