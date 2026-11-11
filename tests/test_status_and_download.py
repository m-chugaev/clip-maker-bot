import asyncio
import os
import sys
import time
from pathlib import Path

import pytest
from aiogram.exceptions import TelegramRetryAfter

from clipmaker.bot import BotApp, ClipStatus
from clipmaker.config import load_settings
from clipmaker.download import (
    STALL_TIMEOUT,
    download_section,
    run_yt_dlp,
    section_timeout,
)
from clipmaker.errors import ClipError
from clipmaker.ffmpeg_util import run_ffmpeg
from clipmaker.progress import ChatEditGate
from clipmaker.queue import JobQueue


class _Method:
    pass


class _Bot:
    def __init__(self) -> None:
        self.edits: list[str] = []
        self.sent: list[str] = []
        self.deleted: list[int] = []
        self.edit_mode = "ok"
        self.send_mode = "ok"
        self._ids = 0

    async def edit_message_text(self, body: str, **kwargs) -> None:
        self.edits.append(body)
        if self.edit_mode == "retry":
            raise TelegramRetryAfter(_Method(), "flood", 325)

    async def send_message(self, chat_id: int, body: str, **kwargs):
        if self.send_mode == "retry":
            self.send_mode = "ok"
            raise TelegramRetryAfter(_Method(), "flood", 0.05)
        self.sent.append(body)
        self._ids += 1
        return type("Msg", (), {"message_id": self._ids})()

    async def delete_message(self, chat_id: int, message_id: int) -> None:
        self.deleted.append(message_id)


def _status(bot: _Bot, gate: ChatEditGate, message_id: int) -> ClipStatus:
    return ClipStatus(bot, 1, message_id, 1, 1, "kate", "0:00", "0:30", gate=gate)


def test_parallel_statuses_share_a_gate_and_final_error_is_a_new_message():
    async def run() -> None:
        bot = _Bot()
        bot.edit_mode = "retry"
        gate = ChatEditGate(5)
        first = _status(bot, gate, 10)
        second = _status(bot, gate, 11)
        await first.edit("download", 10)
        await second.edit("download", 40)
        await first.edit("render", 80)
        assert len(bot.edits) == 1
        assert bot.sent == []
        await first.fail("таймаут скачивания")
        assert len(bot.edits) == 1
        assert len(bot.sent) == 1
        assert "❌" in bot.sent[0]
        assert "Таймаут скачивания" in bot.sent[0]
        assert bot.sent[0].rstrip()[-1] == "⚠" or "⚠️" in bot.sent[0]

    asyncio.run(run())


def test_retry_after_on_the_final_message_is_sent_later():
    async def run() -> None:
        bot = _Bot()
        bot.edit_mode = "retry"
        gate = ChatEditGate(5)
        status = _status(bot, gate, 10)
        await status.edit("download", 10)
        bot.send_mode = "retry"
        await status.fail("таймаут скачивания")
        assert bot.sent == []
        await asyncio.sleep(0.2)
        assert len(bot.sent) == 1
        assert "Таймаут скачивания" in bot.sent[0]

    asyncio.run(run())


def test_unchanged_status_is_not_edited_again():
    async def run() -> None:
        bot = _Bot()
        gate = ChatEditGate(5)
        status = _status(bot, gate, 10)
        await status.edit("download", 10)
        gate.last = -1e9
        await status.edit("download", 10)
        assert len(bot.edits) == 1
        gate.last = -1e9
        await status.edit("download", 55)
        assert len(bot.edits) == 2

    asyncio.run(run())


def test_one_chat_shares_one_gate(tmp_path: Path):
    async def run() -> None:
        bot = _Bot()
        app = BotApp(load_settings({"BOT_TOKEN": "t"}, root=tmp_path), bot, "ffmpeg")
        first = await app._open_status(4, 1, 2, "kate", 0, 30)
        second = await app._open_status(4, 2, 2, "kate", 30, 60)
        other = await app._open_status(9, 1, 1, "kate", 0, 10)
        assert first is not None and second is not None and other is not None
        assert first.gate is second.gate
        assert first.gate is not other.gate

    asyncio.run(run())


def test_finish_edits_the_status_and_does_not_delete_it():
    async def run() -> None:
        bot = _Bot()
        gate = ChatEditGate(5)
        status = _status(bot, gate, 10)
        await status.edit("render", 40)
        await status.finish()
        assert bot.deleted == []
        assert bot.edits[-1].endswith("Готово ✅")
        assert bot.sent == []
        bot.edit_mode = "retry"
        failed = _status(bot, gate, 11)
        await failed.fail("таймаут скачивания")
        assert 11 not in bot.deleted
        assert any("Таймаут скачивания" in item for item in bot.sent)

    asyncio.run(run())


def test_section_timeout_scales_with_length():
    assert section_timeout(0) == 300
    assert section_timeout(10) == 300
    assert section_timeout(15) == 300
    assert section_timeout(16) == 320
    assert section_timeout(30) == 600
    assert section_timeout(180) == 3600


def test_download_section_uses_length_and_stall(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple[list[str], float, float]] = []

    def fake(cmd, timeout, on_progress=None, stall_timeout=STALL_TIMEOUT):
        calls.append((list(cmd), timeout, stall_timeout))
        raise ClipError("stop")

    monkeypatch.setattr("clipmaker.download.run_yt_dlp", fake)
    with pytest.raises(ClipError, match="stop"):
        download_section(
            url="https://www.twitch.tv/videos/1",
            start=10,
            end=40,
            directory=tmp_path,
            pad=2,
            tail=0.25,
            vod_duration=1000,
            ffmpeg_probe=lambda path: None,
            ffmpeg="/usr/bin/ffmpeg",
        )
    assert "-g" in calls[0][0]
    assert calls[0][2] == 120
    assert "--download-sections" in calls[1][0]
    assert calls[1][1] == 600
    assert calls[1][2] == 120


def test_silent_download_is_killed_on_stall():
    started = time.monotonic()
    with pytest.raises(ClipError, match="таймаут скачивания"):
        run_yt_dlp([sys.executable, "-c", "import time; time.sleep(30)"], timeout=30, stall_timeout=0.4)
    assert time.monotonic() - started < 3


def test_download_wall_clock_follows_segment_budget_not_a_fixed_900():
    script = "import time\nwhile True:\n print('download: 5%', flush=True)\n time.sleep(0.05)\n"
    started = time.monotonic()
    with pytest.raises(ClipError, match="таймаут скачивания"):
        run_yt_dlp([sys.executable, "-u", "-c", script], timeout=0.4, stall_timeout=5)
    assert time.monotonic() - started < 3


def test_ffmpeg_timeout_kills_the_process_group(tmp_path: Path):
    marker = tmp_path / "pid"
    script = "\n".join(
        [
            "import pathlib, subprocess, sys, time",
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])",
            f"pathlib.Path({str(marker)!r}).write_text(str(child.pid))",
            "time.sleep(60)",
        ]
    )
    started = time.monotonic()
    with pytest.raises(ClipError, match="таймаут ffmpeg"):
        run_ffmpeg([sys.executable, "-c", script], timeout=1.2)
    assert time.monotonic() - started < 5
    deadline = time.monotonic() + 2
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    pid = int(marker.read_text())
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_progress_resets_the_stall_timer():
    script = "import time\nprint('download: 10%', flush=True)\ntime.sleep(0.3)\nprint('download: 40%', flush=True)\n"
    seen: list[float] = []
    run_yt_dlp(
        [sys.executable, "-u", "-c", script],
        timeout=5,
        stall_timeout=0.8,
        on_progress=seen.append,
    )
    assert seen[0] == 10
    assert seen[-1] == 40


def test_failed_job_does_not_block_the_queue():
    async def run() -> None:
        queue = JobQueue()
        await queue.start()
        order: list[str] = []

        async def bad() -> None:
            order.append("bad")
            raise ClipError("таймаут скачивания")

        async def good() -> None:
            order.append("good")

        await queue.submit(bad)
        await queue.submit(good)
        await queue._queue.join()
        await queue.stop()
        assert order == ["bad", "good"]

    asyncio.run(run())
