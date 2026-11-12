import asyncio
import logging
from pathlib import Path

from clipmaker import text
from clipmaker.bot import deliver_qa_frames, publish_finished
from clipmaker.pipeline import inspect_qa_frames


class _Sent:
    message_id = 7


class _Bot:
    def __init__(self, *, fail_frames: bool = False) -> None:
        self.calls: list[str] = []
        self.media = None
        self.fail_frames = fail_frames

    async def send_video(self, *_args, **_kwargs):
        self.calls.append("video")
        return _Sent()

    async def send_photo(self, *_args, **_kwargs):
        self.calls.append("photo")

    async def send_media_group(self, _chat_id, media):
        self.calls.append("group")
        self.media = media
        if self.fail_frames:
            raise RuntimeError("telegram down")


def _frames(tmp_path: Path, *, small: str | None = None, missing: str | None = None) -> list[Path]:
    names = ("qa-hook.jpg", "qa-middle.jpg", "qa-end.jpg")
    for name in names:
        if name == missing:
            continue
        payload = b"x" if name == small else b"x" * 1000
        (tmp_path / name).write_bytes(payload)
    return inspect_qa_frames(tmp_path)


def test_qaframes_copy_is_short_and_light():
    for line in (text.QAFRAMES_ON, text.QAFRAMES_OFF, text.QAFRAMES_USAGE):
        assert line[0].isupper()
        assert text._ends_with_emoji(line)
    assert "/qaframes" in text.HELP


def test_qa_check_logs_a_bad_frame_and_keeps_the_good_ones(tmp_path: Path, caplog):
    with caplog.at_level(logging.WARNING):
        ready = _frames(tmp_path, small="qa-middle.jpg", missing="qa-end.jpg")
    assert [path.name for path in ready] == ["qa-hook.jpg"]
    assert "qa-middle.jpg" in caplog.text
    assert "qa-end.jpg" in caplog.text


def test_frames_stay_out_of_chat_until_the_toggle_is_on(tmp_path: Path):
    frames = _frames(tmp_path)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")

    async def run(send_frames: bool, fail_frames: bool = False):
        bot = _Bot(fail_frames=fail_frames)
        sent = await publish_finished(
            bot,
            1,
            video,
            caption="Готово 🎬",
            duration=12,
            markup=None,
        )
        await deliver_qa_frames(bot, 1, frames, send_frames=send_frames)
        return bot, sent

    quiet, sent = asyncio.run(run(False))
    assert quiet.calls == ["video"]
    assert sent.message_id == 7

    shown, _sent = asyncio.run(run(True))
    assert shown.calls == ["video", "group"]
    assert "photo" not in shown.calls
    assert [item.caption for item in shown.media] == [text.FRAME_HOOK, text.FRAME_MIDDLE, text.FRAME_END]

    broken, sent = asyncio.run(run(True, fail_frames=True))
    assert broken.calls == ["video", "group"]
    assert sent.message_id == 7

    async def one():
        bot = _Bot()
        await deliver_qa_frames(bot, 1, frames[:1], send_frames=True)
        return bot.calls

    assert asyncio.run(one()) == ["photo"]
