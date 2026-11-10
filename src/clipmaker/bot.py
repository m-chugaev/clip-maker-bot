from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from aiogram import Bot, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.client.telegram import TelegramAPIServer
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import CallbackQuery, FSInputFile, InlineKeyboardButton, InlineKeyboardMarkup, Message

from clipmaker import text
from clipmaker.analyze import analyze_vod
from clipmaker.config import Settings
from clipmaker.download import download_section, fetch_metadata
from clipmaker.errors import ClipError, public_error
from clipmaker.ffmpeg_util import extract_frame, probe_media
from clipmaker.graph import Crop
from clipmaker.moments import Candidate, button_label
from clipmaker.pipeline import ClipSpec, run_clip
from clipmaker.presets import PresetStore, UserPrefs, normalize_login, resolve_overlay
from clipmaker.queue import JobQueue
from clipmaker.timeparse import (
    ParsedMessage,
    TimeRange,
    format_hms,
    parse_crop_spec,
    parse_message,
    split_crop_args,
)

logger = logging.getLogger(__name__)


@dataclass
class Session:
    generation: int = 0
    vod_url: str | None = None
    vod_id: str | None = None
    channel: str | None = None
    vod_duration: float = 0.0
    ranges: tuple[TimeRange, ...] = ()
    overlay: bool | None = None
    no_webcam: bool = False
    awaiting: str | None = None
    src_w: int = 1920
    src_h: int = 1080
    candidates: tuple[Candidate, ...] = ()
    touched: float = field(default_factory=time.time)


def make_bot(settings: Settings) -> Bot:
    session = None
    if settings.local_bot_api_url:
        session = AiohttpSession(
            api=TelegramAPIServer.from_base(settings.local_bot_api_url, is_local=True),
            timeout=900,
        )
    else:
        session = AiohttpSession(timeout=900)
    return Bot(token=settings.bot_token, session=session, default=DefaultBotProperties())


class BotApp:
    def __init__(self, settings: Settings, bot: Bot, ffmpeg: str) -> None:
        self.settings = settings
        self.bot = bot
        self.ffmpeg = ffmpeg
        self.router = Router()
        self.sessions: dict[int, Session] = {}
        self.presets = PresetStore(settings.presets_path)
        self.prefs = UserPrefs(settings.prefs_path)
        self.queue = JobQueue()
        self.router.message.register(self.on_start, CommandStart())
        self.router.message.register(self.on_cancel, Command("cancel"))
        self.router.message.register(self.on_crop, Command("crop"))
        self.router.message.register(self.on_nocam, Command("nocam"))
        self.router.message.register(self.on_presets, Command("presets"))
        self.router.message.register(self.on_overlay, Command("overlay"))
        self.router.message.register(self.on_text, F.text)
        self.router.callback_query.register(self.on_pick, F.data.startswith("pick:"))

    def _session(self, user_id: int) -> Session:
        session = self.sessions.get(user_id)
        if session is None:
            session = Session()
            self.sessions[user_id] = session
        session.touched = time.time()
        return session

    def _alive(self, user_id: int, generation: int) -> bool:
        session = self.sessions.get(user_id)
        return session is not None and session.generation == generation

    async def _allowed(self, message: Message) -> bool:
        user = message.from_user
        if user is None or user.id not in self.settings.allowed_user_ids:
            if user is not None:
                await message.answer(text.ACCESS)
            return False
        return True

    async def on_start(self, message: Message) -> None:
        if not await self._allowed(message):
            return
        await message.answer(text.HELP)

    async def on_cancel(self, message: Message) -> None:
        if not await self._allowed(message):
            return
        session = self._session(message.from_user.id)
        session.generation += 1
        session.awaiting = None
        session.ranges = ()
        session.candidates = ()
        await message.answer(text.CANCELLED)

    async def on_presets(self, message: Message) -> None:
        if not await self._allowed(message):
            return
        rows = self.presets.items()
        if not rows:
            await message.answer(text.PRESETS_EMPTY)
            return
        lines = [f"{login} {crop.key()}" for login, crop in rows]
        await message.answer("\n".join(lines))

    async def on_overlay(self, message: Message, command: CommandObject) -> None:
        if not await self._allowed(message):
            return
        arg = (command.args or "").strip().lower()
        if arg in {"on", "1", "да", "вкл"}:
            enabled = True
        elif arg in {"off", "0", "нет", "выкл"}:
            enabled = False
        else:
            await message.answer("+оверлей / -оверлей")
            return
        self.prefs.set_overlay(message.from_user.id, enabled)
        await message.answer(text.OVERLAY_ON if enabled else text.OVERLAY_OFF)

    async def on_crop(self, message: Message, command: CommandObject) -> None:
        if not await self._allowed(message):
            return
        try:
            login, spec = split_crop_args(command.args or "")
            x, y, w, h = parse_crop_spec(spec)
        except ValueError:
            await message.answer(text.BAD_CROP)
            return
        session = self._session(message.from_user.id)
        channel = normalize_login(login or session.channel or "")
        if not channel:
            await message.answer(text.NO_ACTIVE)
            return
        ref_w = session.src_w or 1920
        ref_h = session.src_h or 1080
        crop = Crop(x, y, w, h, ref_w, ref_h)
        if not self._crop_fits(crop):
            await message.answer(text.BAD_CROP)
            return
        self.presets.set(channel, crop)
        await message.answer(text.crop_saved(channel, x, y, w, h))
        if login is None and session.ranges and session.awaiting == "crop":
            session.awaiting = None
            session.no_webcam = False
            session.generation += 1
            await self._enqueue_renders(message.from_user.id, message.chat.id, session.generation, crop, False)

    async def on_nocam(self, message: Message, command: CommandObject) -> None:
        if not await self._allowed(message):
            return
        session = self._session(message.from_user.id)
        if session.channel is None and not session.ranges:
            await message.answer(text.NO_ACTIVE)
            return
        save = (command.args or "").strip().lower() == "save"
        crop = Crop(0, 0, 0, 0, no_webcam=True)
        if save and session.channel:
            self.presets.set(session.channel, crop)
        session.no_webcam = True
        session.awaiting = None
        session.generation += 1
        await message.answer("без вебки")
        if session.ranges:
            await self._enqueue_renders(message.from_user.id, message.chat.id, session.generation, crop, True)

    async def on_text(self, message: Message) -> None:
        if not await self._allowed(message):
            return
        session = self._session(message.from_user.id)
        body = message.text or ""
        if session.awaiting == "crop":
            try:
                x, y, w, h = parse_crop_spec(body)
            except ValueError:
                parsed = self._parse_or_none(body)
                if parsed and (parsed.url or parsed.ranges):
                    await self._begin(message, parsed)
                    return
                await message.answer(text.BAD_CROP)
                return
            if not self._accept_inline_crop(session, x, y, w, h):
                await message.answer(text.BAD_CROP)
                return
            await message.answer(text.crop_saved(session.channel or "", x, y, w, h))
            session.awaiting = None
            session.no_webcam = False
            session.generation += 1
            crop = self.presets.get(session.channel or "")
            if crop and session.ranges:
                await self._enqueue_renders(
                    message.from_user.id,
                    message.chat.id,
                    session.generation,
                    crop,
                    False,
                )
            return
        parsed = self._parse_or_none(body)
        if parsed is None:
            await message.answer(text.BAD_RANGE)
            return
        if not parsed.url and not parsed.ranges:
            await message.answer(text.BAD_RANGE)
            return
        await self._begin(message, parsed)

    async def on_pick(self, query: CallbackQuery) -> None:
        user = query.from_user
        if user is None or user.id not in self.settings.allowed_user_ids:
            await query.answer()
            return
        await query.answer()
        message = query.message
        if message is None:
            return
        session = self._session(user.id)
        if session.awaiting != "pick":
            await message.answer(text.STALE)
            return
        try:
            index = int((query.data or "").split(":", 1)[1])
            candidate = session.candidates[index]
        except (IndexError, ValueError):
            await message.answer(text.STALE)
            return
        session.ranges = (TimeRange(candidate.start, candidate.end),)
        session.candidates = ()
        session.awaiting = None
        session.generation += 1
        generation = session.generation
        await self.queue.submit(
            lambda: self._dispatch_ranges(user.id, message.chat.id, generation)
        )

    def _parse_or_none(self, body: str) -> ParsedMessage | None:
        try:
            return parse_message(body)
        except ValueError:
            return None

    def _crop_fits(self, crop: Crop) -> bool:
        if crop.no_webcam:
            return True
        try:
            from clipmaker.graph import fit_crop

            fit_crop(crop, crop.ref_width, crop.ref_height)
        except ClipError:
            return False
        return True

    def _accept_inline_crop(self, session: Session, x: int, y: int, w: int, h: int) -> bool:
        if not session.channel:
            return False
        crop = Crop(x, y, w, h, session.src_w or 1920, session.src_h or 1080)
        if not self._crop_fits(crop):
            return False
        self.presets.set(session.channel, crop)
        return True

    async def _begin(self, message: Message, parsed: ParsedMessage) -> None:
        user_id = message.from_user.id
        session = self._session(user_id)
        session.generation += 1
        generation = session.generation
        if parsed.url:
            session.vod_url = parsed.url
            session.vod_id = parsed.vod_id
            session.channel = None
            session.vod_duration = 0
        if parsed.ranges:
            session.ranges = parsed.ranges
        session.overlay = parsed.overlay
        if parsed.no_webcam:
            session.no_webcam = True
        session.awaiting = None
        session.candidates = ()
        if not session.vod_url:
            await message.answer(text.NEED_URL)
            return
        await self.queue.submit(lambda: self._job_start(user_id, message.chat.id, generation))

    async def _job_start(self, user_id: int, chat_id: int, generation: int) -> None:
        session = self.sessions[user_id]
        if session.generation != generation or not session.vod_url:
            return
        try:
            if not session.channel or session.vod_duration <= 0:
                meta = await asyncio.to_thread(fetch_metadata, session.vod_url, ffmpeg=self.ffmpeg)
                if not self._alive(user_id, generation):
                    return
                session.channel = meta.channel
                session.vod_id = meta.video_id
                session.vod_duration = meta.duration
            if not session.ranges:
                await self._job_propose(user_id, chat_id, generation)
                return
            self._validate_ranges(session)
            await self._dispatch_ranges(user_id, chat_id, generation)
        except Exception as exc:
            logger.exception("request failed")
            await self._fail(chat_id, exc)

    def _validate_ranges(self, session: Session) -> None:
        for item in session.ranges:
            if item.duration > self.settings.max_clip_seconds:
                raise ClipError(f"фрагмент длиннее {int(self.settings.max_clip_seconds)} с")
            if item.duration < 0.4:
                raise ClipError("слишком короткий фрагмент")
            if session.vod_duration and item.end > session.vod_duration + 1:
                raise ClipError("диапазон за концом VOD")

    async def _dispatch_ranges(self, user_id: int, chat_id: int, generation: int) -> None:
        if not self._alive(user_id, generation):
            return
        session = self.sessions[user_id]
        if session.no_webcam:
            crop = Crop(0, 0, 0, 0, no_webcam=True)
            await self._enqueue_renders(user_id, chat_id, generation, crop, True)
            return
        preset = self.presets.get(session.channel or "")
        if preset is not None:
            await self._enqueue_renders(user_id, chat_id, generation, preset, preset.no_webcam)
            return
        await self._ask_crop(user_id, chat_id, generation)

    async def _ask_crop(self, user_id: int, chat_id: int, generation: int) -> None:
        session = self.sessions[user_id]
        if not session.ranges or not session.vod_url:
            return
        start = session.ranges[0].start
        end = min(session.ranges[0].end, start + 1.5)
        if end <= start:
            end = start + 1.5
        work = Path(tempfile.mkdtemp(prefix="preview-", dir=self.settings.temp_dir))
        try:
            section = await asyncio.to_thread(
                download_section,
                url=session.vod_url,
                start=start,
                end=end,
                directory=work / "src",
                pad=self.settings.section_pad_seconds,
                tail=self.settings.section_tail_seconds,
                vod_duration=session.vod_duration or None,
                ffmpeg_probe=lambda path: probe_media(self.ffmpeg, path),
                ffmpeg=self.ffmpeg,
            )
            info = await asyncio.to_thread(probe_media, self.ffmpeg, section.path)
            frame = work / "frame.jpg"
            await asyncio.to_thread(extract_frame, self.ffmpeg, section.path, frame, 0.2)
            if not self._alive(user_id, generation):
                return
            session.src_w = info.width
            session.src_h = info.height
            session.awaiting = "crop"
            await self.bot.send_photo(
                chat_id,
                FSInputFile(frame),
                caption=text.crop_prompt(session.channel or "", info.width, info.height),
            )
        except Exception as exc:
            logger.exception("preview failed")
            await self._fail(chat_id, exc)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    async def _enqueue_renders(
        self,
        user_id: int,
        chat_id: int,
        generation: int,
        crop: Crop,
        no_webcam: bool,
    ) -> None:
        if not self._alive(user_id, generation):
            return
        session = self.sessions[user_id]
        overlay = resolve_overlay(session.overlay, self.prefs.overlay(user_id), self.settings.overlay_default)
        for item in session.ranges:
            spec = ClipSpec(
                url=session.vod_url or "",
                vod_id=session.vod_id or "",
                channel=session.channel or "",
                start=item.start,
                end=item.end,
                overlay=overlay,
                no_webcam=no_webcam,
                crop=None if no_webcam else crop,
                vod_duration=session.vod_duration,
            )
            await self.queue.submit(lambda spec=spec: self._job_render(chat_id, spec))

    async def _job_render(self, chat_id: int, spec: ClipSpec) -> None:
        work = Path(tempfile.mkdtemp(prefix="clip-", dir=self.settings.temp_dir))
        try:
            path = await asyncio.to_thread(run_clip, spec, self.settings, work, self.ffmpeg)
            caption = f"{spec.channel} {format_hms(spec.start)}–{format_hms(spec.end)}"
            await self.bot.send_video(
                chat_id,
                FSInputFile(path),
                caption=caption,
                width=1080,
                height=1920,
                supports_streaming=True,
                duration=max(1, int(round(spec.end - spec.start))),
            )
        except Exception as exc:
            logger.exception("render failed")
            await self._fail(chat_id, exc)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    async def _job_propose(self, user_id: int, chat_id: int, generation: int) -> None:
        session = self.sessions[user_id]
        if session.vod_duration > self.settings.analyze_max_seconds:
            hours = max(1, int(self.settings.analyze_max_seconds // 3600))
            await self.bot.send_message(chat_id, text.too_long_vod(hours))
            return
        work = Path(tempfile.mkdtemp(prefix="analyze-", dir=self.settings.temp_dir))
        try:
            candidates = await asyncio.to_thread(
                analyze_vod,
                session.vod_url,
                session.vod_id,
                session.vod_duration,
                self.settings,
                work,
                self.ffmpeg,
            )
        except Exception as exc:
            logger.exception("analyze failed")
            await self._fail(chat_id, exc)
            return
        finally:
            shutil.rmtree(work, ignore_errors=True)
        if not self._alive(user_id, generation):
            return
        if not candidates:
            await self.bot.send_message(chat_id, text.NO_PEAKS)
            return
        session.candidates = tuple(candidates)
        session.awaiting = "pick"
        keyboard = InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text=button_label(candidate), callback_data=f"pick:{index}")]
                for index, candidate in enumerate(candidates)
            ]
        )
        await self.bot.send_message(chat_id, text.PICK, reply_markup=keyboard)

    async def _fail(self, chat_id: int, exc: BaseException) -> None:
        try:
            await self.bot.send_message(chat_id, text.error_text(public_error(exc)))
        except Exception:
            logger.exception("failed to report error")
