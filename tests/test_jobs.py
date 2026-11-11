import asyncio
import time
from pathlib import Path

from clipmaker import text
from clipmaker.bot import BotApp
from clipmaker.config import load_settings
from clipmaker.graph import Crop
from clipmaker.jobs import (
    JobStore,
    clip_from_payload,
    clip_payload,
    parse_restart,
    restart_callback,
)
from clipmaker.pipeline import ClipSpec


class _User:
    def __init__(self, user_id: int) -> None:
        self.id = user_id


class _Query:
    def __init__(self, data: str, user_id: int) -> None:
        self.data = data
        self.from_user = _User(user_id)
        self.answers: list[str | None] = []

    async def answer(self, body: str | None = None, **kwargs) -> None:
        self.answers.append(body)


class _Bot:
    async def send_message(self, *args, **kwargs):
        return type("Msg", (), {"message_id": 1})()


def test_say_starts_with_a_capital_and_ends_with_an_emoji():
    assert text.say("таймаут скачивания") == "Таймаут скачивания ⚠️"
    assert text.say("Готово ✅") == "Готово ✅"
    assert text.say("") == "Что-то пошло не так ⚠️"
    assert text.HELP[0].isupper()
    assert text._ends_with_emoji(text.HELP)
    assert text.RESTART == "🔄 Перезапустить"
    assert text.ALREADY_RUNNING.endswith("⏳")
    assert text.DONE == "Готово ✅"


def test_job_file_survives_a_new_process_and_drops_old_rows(tmp_path: Path):
    path = tmp_path / "data" / "jobs.json"
    store = JobStore(path)
    fresh_id = store.save(
        5,
        7,
        "suggest",
        {"url": "https://twitch.tv/videos/1", "windows": [[8, 13]]},
    )
    old_id = store.save(
        5,
        7,
        "clip",
        {"url": "https://twitch.tv/videos/1"},
        created=time.time() - 8 * 24 * 3600,
    )
    store.prune()
    assert store.get(old_id) is None
    assert store.get(fresh_id) is not None
    loaded = JobStore(path)
    assert loaded.get(old_id) is None
    kept = loaded.get(fresh_id)
    assert kept is not None
    assert kept.user_id == 5
    assert kept.chat_id == 7
    assert kept.kind == "suggest"
    assert kept.payload["windows"] == [[8, 13]]
    data = restart_callback(fresh_id)
    assert parse_restart(data) == fresh_id
    assert len(data.encode()) <= 64
    assert parse_restart("mom:1") is None


def test_clip_spec_roundtrip():
    spec = ClipSpec(
        "https://twitch.tv/videos/9",
        "9",
        "kate",
        10,
        40,
        True,
        False,
        Crop(1, 2, 3, 4, 1920, 1080),
        500,
    )
    assert clip_from_payload(clip_payload(spec)) == spec
    bare = ClipSpec(
        "https://twitch.tv/videos/9",
        "9",
        "kate",
        1,
        2,
        False,
        True,
        None,
        10,
    )
    assert clip_from_payload(clip_payload(bare)).crop is None
    assert clip_from_payload(clip_payload(bare)).no_webcam is True


def test_restart_button_is_owner_only_and_skips_a_running_job(tmp_path: Path):
    async def run() -> None:
        settings = load_settings(
            {"BOT_TOKEN": "t", "ALLOWED_USER_IDS": "5,9"},
            root=tmp_path,
        )
        app = BotApp(settings, _Bot(), "ffmpeg")
        job_id = app.jobs.save(
            5,
            7,
            "clip",
            {
                "url": "https://www.twitch.tv/videos/1",
                "vod_id": "1",
                "channel": "kate",
                "start": 1,
                "end": 4,
                "overlay": False,
                "no_webcam": True,
                "vod_duration": 100,
                "crop": None,
            },
        )
        data = restart_callback(job_id)
        owner = _Query(data, 5)
        await app.on_restart(owner)
        assert owner.answers == [text.RESTARTED]
        assert job_id in app._running
        assert app.queue._queue.qsize() == 1
        again = _Query(data, 5)
        await app.on_restart(again)
        assert again.answers == [text.ALREADY_RUNNING]
        assert app.queue._queue.qsize() == 1
        other = _Query(data, 9)
        await app.on_restart(other)
        assert other.answers == [text.ACCESS]
        missing = _Query("re:missing", 5)
        await app.on_restart(missing)
        assert missing.answers == [text.STALE]
        reloaded = JobStore(settings.jobs_path)
        assert reloaded.get(job_id) is not None
        assert job_id not in BotApp(settings, _Bot(), "ffmpeg")._running

    asyncio.run(run())
