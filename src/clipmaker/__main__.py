from __future__ import annotations

import asyncio
import logging
import os
import shutil
import time
from pathlib import Path

from aiogram import Dispatcher

from clipmaker.bot import BotApp, make_bot
from clipmaker.config import load_settings, project_root
from clipmaker.ffmpeg_util import resolve_ffmpeg


def configure_logging() -> None:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    logging.getLogger("aiogram").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def sweep_temp(root: Path, max_age_hours: float = 24) -> None:
    if not root.exists():
        return
    now = time.time()
    for child in root.iterdir():
        try:
            if child.is_dir() and now - child.stat().st_mtime > max_age_hours * 3600:
                shutil.rmtree(child, ignore_errors=True)
        except OSError:
            continue


async def async_main() -> None:
    settings = load_settings(root=project_root())
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.temp_dir.mkdir(parents=True, exist_ok=True)
    settings.whisper_cache.mkdir(parents=True, exist_ok=True)
    sweep_temp(settings.temp_dir)
    ffmpeg = resolve_ffmpeg(settings.ffmpeg_path or None, settings.root)
    bot = make_bot(settings)
    app = BotApp(settings, bot, ffmpeg)
    dispatcher = Dispatcher()
    dispatcher.include_router(app.router)
    logging.getLogger(__name__).info("ffmpeg %s users %s", ffmpeg, len(settings.allowed_user_ids))
    await app.queue.start()
    logging.getLogger(__name__).info("polling started")
    try:
        await dispatcher.start_polling(bot, drop_pending_updates=True)
    finally:
        await app.queue.stop()
        await bot.session.close()


def main() -> None:
    configure_logging()
    try:
        asyncio.run(async_main())
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
