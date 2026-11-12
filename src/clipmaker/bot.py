from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from aiogram import Bot, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.client.telegram import TelegramAPIServer
from aiogram.exceptions import TelegramRetryAfter
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import (
    CallbackQuery,
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputMediaPhoto,
    Message,
)

from clipmaker import text
from clipmaker.chat import download_chat
from clipmaker.clips import download_clips
from clipmaker.config import Settings
from clipmaker.download import download_section, fetch_metadata
from clipmaker.edit import (
    EditPlan,
    approval_text,
    build_description,
    build_tags,
    normalize_title,
    parse_hook_offset,
    with_hook,
    with_title,
)
from clipmaker.errors import ClipError, public_error
from clipmaker.ffmpeg_util import extract_frame, extract_frames, probe_media
from clipmaker.graph import Crop
from clipmaker.jobs import (
    JobStore,
    SavedJob,
    clip_from_payload,
    clip_payload,
    parse_restart,
    restart_callback,
)
from clipmaker.pipeline import ClipSpec, inspect_qa_frames, prepare_clip, render_source
from clipmaker.presets import (
    PresetStore,
    UserPrefs,
    normalize_login,
    resolve_hookcheck,
    resolve_overlay,
    resolve_qaframes,
)
from clipmaker.progress import ChatEditGate, format_done, format_failure, format_status
from clipmaker.queue import JobQueue
from clipmaker.suggest import (
    PAGE_SIZE,
    SUGGEST_STAGES,
    Moment,
    adjust_index,
    chat_progress,
    format_moments,
    gather_moments,
    moment_buttons,
    parse_adjust,
    read_segment_cache,
    segment_cache_path,
    segment_spans,
    shift_moment,
    write_segment_cache,
)
from clipmaker.timeparse import (
    ParsedMessage,
    TimeRange,
    clamp_ranges,
    format_hms,
    parse_crop_spec,
    parse_message,
    split_crop_args,
    split_request,
)
from clipmaker.webcam import detect_webcam, load_frames, model_path, save_preview
from clipmaker.youtube import (
    YOUTUBE_STAGES,
    ClipStore,
    YoutubeDraft,
    accept_title,
    apply_callback,
    ask_button,
    confirm_buttons,
    connected,
    load_credentials,
    parse_youtube_callback,
    shorts_link,
    studio_link,
    upload_video,
    youtube_error,
)

logger = logging.getLogger(__name__)

_QA_CAPTIONS = {
    "qa-hook.jpg": text.FRAME_HOOK,
    "qa-middle.jpg": text.FRAME_MIDDLE,
    "qa-end.jpg": text.FRAME_END,
}


async def publish_finished(
    bot: Bot,
    chat_id: int,
    video: Path,
    *,
    caption: str,
    duration: int,
    markup: InlineKeyboardMarkup | None,
) -> Message:
    return await bot.send_video(
        chat_id,
        FSInputFile(video),
        caption=caption,
        width=1080,
        height=1920,
        supports_streaming=True,
        duration=duration,
        reply_markup=markup,
    )


async def deliver_qa_frames(bot: Bot, chat_id: int, frames: list[Path], *, send_frames: bool) -> None:
    if not send_frames or not frames:
        return
    try:
        await _send_qa_album(bot, chat_id, frames)
    except Exception:
        logger.warning("qa frame send failed", exc_info=True)


async def _send_qa_album(bot: Bot, chat_id: int, frames: list[Path]) -> None:
    if len(frames) == 1:
        path = frames[0]
        await bot.send_photo(chat_id, FSInputFile(path), caption=_QA_CAPTIONS.get(path.name, text.FRAME_HOOK))
        return
    media = [
        InputMediaPhoto(media=FSInputFile(path), caption=_QA_CAPTIONS.get(path.name, text.FRAME_HOOK))
        for path in frames
    ]
    await bot.send_media_group(chat_id, media)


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
    moments: tuple[Moment, ...] = ()
    moment_page: int = 0
    selected: set[int] = field(default_factory=set)
    list_message_id: int | None = None
    proposal: Crop | None = None
    yt_message_id: int | None = None
    yt_title: str = ""
    pending_plan: EditPlan | None = None
    pending_event: asyncio.Event | None = None
    pending_decision: str = ""
    pending_duration: float = 0.0
    touched: float = field(default_factory=time.time)


class ClipStatus:
    def __init__(
        self,
        bot: Bot,
        chat_id: int,
        message_id: int,
        index: int,
        total: int,
        channel: str,
        start: str,
        end: str,
        *,
        title: str | None = None,
        stages: tuple[tuple[str, str], ...] | None = None,
        percent_keys: frozenset[str] | None = None,
        stage: str = "queue",
        gate: ChatEditGate | None = None,
        markup: InlineKeyboardMarkup | None = None,
    ) -> None:
        self.bot = bot
        self.chat_id = chat_id
        self.message_id = message_id
        self.index = index
        self.total = total
        self.channel = channel
        self.start = start
        self.end = end
        self.title = title
        self.stages = stages
        self.percent_keys = percent_keys
        self.started = time.monotonic()
        self.stage = stage
        self.percent: float | None = None
        self.detail: str | None = None
        self.closed = False
        self.gate = gate or ChatEditGate()
        self.markup = markup
        self.lock = asyncio.Lock()
        self.task: asyncio.Task[None] | None = None

    async def edit(
        self,
        stage: str,
        percent: float | None = None,
        detail: str | None = None,
        *,
        force: bool = False,
    ) -> None:
        del force
        async with self.lock:
            if self.closed:
                return
            changed = stage != self.stage
            self.stage = stage
            if detail is not None:
                self.detail = detail
            elif changed:
                self.detail = None
            if percent is not None:
                self.percent = percent
            elif changed:
                self.percent = None
            await self._publish(self._body())

    async def clock(self) -> None:
        try:
            while not self.closed:
                await asyncio.sleep(self.gate.interval)
                async with self.lock:
                    if self.closed:
                        return
                    await self._publish(self._body())
        except asyncio.CancelledError:
            raise

    async def fail(self, reason: str) -> None:
        await self._deliver(
            format_failure(
                index=self.index,
                total=self.total,
                channel=self.channel,
                start=self.start,
                end=self.end,
                reason=text.say(reason),
                title=self.title,
            )
        )

    async def finish(self, line: str | None = None) -> None:
        await self._deliver(
            format_done(
                index=self.index,
                total=self.total,
                channel=self.channel,
                start=self.start,
                end=self.end,
                title=self.title,
                line=line or text.DONE,
            )
        )

    async def _deliver(self, body: str) -> None:
        async with self.lock:
            self.closed = True
            decision = self.gate.claim_final(time.monotonic(), self.message_id, body)
            delivered = decision == "same"
            if decision == "send":
                delivered = await self._send_edit(body)
        if not delivered:
            await self._notify(body)

    def _body(self) -> str:
        return format_status(
            index=self.index,
            total=self.total,
            channel=self.channel,
            start=self.start,
            end=self.end,
            elapsed=time.monotonic() - self.started,
            stage=self.stage,
            percent=self.percent,
            title=self.title,
            stages=self.stages,
            percent_keys=self.percent_keys,
            detail=self.detail,
        )

    async def _publish(self, body: str) -> None:
        if self.gate.claim(time.monotonic(), self.message_id, body) != "send":
            return
        await self._send_edit(body)

    async def _send_edit(self, body: str) -> bool:
        try:
            await self.bot.edit_message_text(
                body,
                chat_id=self.chat_id,
                message_id=self.message_id,
                parse_mode="HTML",
                reply_markup=self.markup,
            )
        except TelegramRetryAfter as exc:
            self.gate.rollback(self.message_id)
            self.gate.block(time.monotonic(), float(exc.retry_after))
            logger.warning("status edit paused for %s s", exc.retry_after)
            return False
        except Exception as exc:
            self.gate.rollback(self.message_id)
            if "not modified" in str(exc).lower():
                self.gate.sent[self.message_id] = body
                return True
            logger.warning("status edit failed: %s", exc)
            return False
        self.gate.commit(self.message_id)
        return True

    async def _notify(self, body: str) -> None:
        try:
            await self.bot.send_message(self.chat_id, body, parse_mode="HTML", reply_markup=self.markup)
        except TelegramRetryAfter as exc:
            self.gate.block(time.monotonic(), float(exc.retry_after))
            task = asyncio.create_task(self._notify_later(body, float(exc.retry_after)))
            self.gate.track(task)
        except Exception:
            logger.exception("failed to report status")

    async def _notify_later(self, body: str, delay: float) -> None:
        await asyncio.sleep(max(0.0, delay))
        try:
            await self.bot.send_message(self.chat_id, body, parse_mode="HTML", reply_markup=self.markup)
        except Exception:
            logger.exception("failed to report status")


def _moment_keyboard(total: int, page: int, selected: set[int]) -> InlineKeyboardMarkup:
    rows = [
        [InlineKeyboardButton(text=label, callback_data=data) for label, data in row]
        for row in moment_buttons(total, page, selected)
    ]
    return InlineKeyboardMarkup(inline_keyboard=rows)


def _yt_ask_keyboard() -> InlineKeyboardMarkup:
    label, data = ask_button()
    return InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text=label, callback_data=data)]])


def _edit_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text=text.SHOOT, callback_data="ed:go"),
                InlineKeyboardButton(text=text.EDIT_TITLE_BUTTON, callback_data="ed:title"),
                InlineKeyboardButton(text=text.EDIT_HOOK_BUTTON, callback_data="ed:hook"),
            ]
        ]
    )


def _yt_confirm_keyboard(message_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text=label, callback_data=data)]
            for label, data in confirm_buttons(message_id)
        ]
    )


def _crop_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text=text.CROP_OK, callback_data="crop:ok"),
                InlineKeyboardButton(text=text.CROP_OFF, callback_data="crop:off"),
            ]
        ]
    )


def _restart_keyboard(job_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[[InlineKeyboardButton(text=text.RESTART, callback_data=restart_callback(job_id))]]
    )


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
        self.clips = ClipStore(settings.youtube_index_path, settings.youtube_clips_dir)
        self.queue = JobQueue()
        self.jobs = JobStore(settings.jobs_path)
        self._running: set[str] = set()
        self._yt_busy: set[int] = set()
        self._edit_gates: dict[int, ChatEditGate] = {}
        self.router.message.register(self.on_start, CommandStart())
        self.router.message.register(self.on_cancel, Command("cancel"))
        self.router.message.register(self.on_youtube, Command("youtube"))
        self.router.message.register(self.on_crop, Command("crop"))
        self.router.message.register(self.on_nocam, Command("nocam"))
        self.router.message.register(self.on_presets, Command("presets"))
        self.router.message.register(self.on_overlay, Command("overlay"))
        self.router.message.register(self.on_hookcheck, Command("hookcheck"))
        self.router.message.register(self.on_qaframes, Command("qaframes"))
        self.router.message.register(self.on_text, F.text)
        self.router.callback_query.register(self.on_moment, F.data.startswith("mom:"))
        self.router.callback_query.register(self.on_crop_choice, F.data.startswith("crop:"))
        self.router.callback_query.register(self.on_youtube_button, F.data.startswith("yt:"))
        self.router.callback_query.register(self.on_edit, F.data.startswith("ed:"))
        self.router.callback_query.register(self.on_restart, F.data.startswith("re:"))

    def _edit_gate(self, chat_id: int) -> ChatEditGate:
        gate = self._edit_gates.get(chat_id)
        if gate is None:
            gate = ChatEditGate()
            self._edit_gates[chat_id] = gate
        return gate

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

    async def on_youtube(self, message: Message) -> None:
        if not await self._allowed(message):
            return
        if not self._youtube_configured():
            await message.answer(text.YT_NOT_CONFIGURED)
            return
        if connected(self.settings.youtube_token_path):
            await message.answer(text.YT_CONNECTED)
            return
        await message.answer(text.YT_NO_LOGIN)

    def _youtube_configured(self) -> bool:
        return self.settings.youtube_client_secrets.is_file()

    async def on_cancel(self, message: Message) -> None:
        if not await self._allowed(message):
            return
        session = self._session(message.from_user.id)
        self._release_edit(session, "cancel")
        session.generation += 1
        session.awaiting = None
        session.ranges = ()
        session.moments = ()
        session.moment_page = 0
        session.selected = set()
        session.list_message_id = None
        session.proposal = None
        session.yt_message_id = None
        session.yt_title = ""
        await message.answer(text.CANCELLED)

    async def on_presets(self, message: Message) -> None:
        if not await self._allowed(message):
            return
        rows = self.presets.items()
        if not rows:
            await message.answer(text.PRESETS_EMPTY)
            return
        await message.answer(text.presets_text([(login, crop.key()) for login, crop in rows]))

    async def on_overlay(self, message: Message, command: CommandObject) -> None:
        if not await self._allowed(message):
            return
        arg = (command.args or "").strip().lower()
        if arg in {"on", "1", "да", "вкл"}:
            enabled = True
        elif arg in {"off", "0", "нет", "выкл"}:
            enabled = False
        else:
            await message.answer(text.OVERLAY_USAGE)
            return
        self.prefs.set_overlay(message.from_user.id, enabled)
        await message.answer(text.OVERLAY_ON if enabled else text.OVERLAY_OFF)

    async def on_hookcheck(self, message: Message, command: CommandObject) -> None:
        if not await self._allowed(message):
            return
        arg = (command.args or "").strip().lower()
        if arg in {"on", "1", "да", "вкл"}:
            enabled = True
        elif arg in {"off", "0", "нет", "выкл"}:
            enabled = False
        else:
            await message.answer(text.HOOKCHECK_USAGE)
            return
        self.prefs.set_hookcheck(message.from_user.id, enabled)
        await message.answer(text.HOOKCHECK_ON if enabled else text.HOOKCHECK_OFF)

    async def on_qaframes(self, message: Message, command: CommandObject) -> None:
        if not await self._allowed(message):
            return
        arg = (command.args or "").strip().lower()
        if arg in {"on", "1", "да", "вкл"}:
            enabled = True
        elif arg in {"off", "0", "нет", "выкл"}:
            enabled = False
        else:
            await message.answer(text.QAFRAMES_USAGE)
            return
        self.prefs.set_qaframes(message.from_user.id, enabled)
        await message.answer(text.QAFRAMES_ON if enabled else text.QAFRAMES_OFF)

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
        await message.answer(text.NO_WEBCAM)
        if session.ranges:
            await self._enqueue_renders(message.from_user.id, message.chat.id, session.generation, crop, True)

    async def on_text(self, message: Message) -> None:
        if not await self._allowed(message):
            return
        session = self._session(message.from_user.id)
        body = message.text or ""
        if session.awaiting == "yt-title":
            try:
                title = accept_title(body)
            except ValueError:
                await message.answer(text.YT_EMPTY)
                return
            session.yt_title = title
            session.awaiting = None
            if session.yt_message_id is None:
                await message.answer(text.STALE)
                return
            await message.answer(title, reply_markup=_yt_confirm_keyboard(session.yt_message_id))
            return
        if session.awaiting in {"edit-title", "edit-hook"}:
            if "twitch.tv" in body.lower() or body.strip().lower().startswith("http"):
                parsed = self._parse_or_none(body)
                if parsed and (parsed.url or parsed.ranges):
                    await self._begin(message, parsed)
                    return
            plan = session.pending_plan
            if not isinstance(plan, EditPlan):
                session.awaiting = None
                await message.answer(text.STALE)
                return
            if session.awaiting == "edit-title":
                title = normalize_title(body)
                if title is None:
                    await message.answer(text.APPROVE_BAD_TITLE)
                    return
                session.pending_plan = with_title(plan, title)
            else:
                offset = parse_hook_offset(body, session.pending_duration)
                if offset is None:
                    await message.answer(text.APPROVE_BAD_HOOK)
                    return
                session.pending_plan = with_hook(plan, offset, session.pending_duration)
            session.awaiting = None
            await message.answer(approval_text(session.pending_plan), reply_markup=_edit_keyboard())
            return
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
        if session.awaiting == "pick" and session.moments:
            adjustment = parse_adjust(body)
            if adjustment is not None:
                await self._adjust_moment(message, session, adjustment)
                return
        parsed = self._parse_or_none(body)
        if parsed is None:
            await message.answer(text.BAD_RANGE)
            return
        if not parsed.url and not parsed.ranges:
            await message.answer(text.BAD_RANGE)
            return
        await self._begin(message, parsed)

    async def on_moment(self, query: CallbackQuery) -> None:
        user = query.from_user
        if user is None or user.id not in self.settings.allowed_user_ids:
            await query.answer(text.ACCESS)
            return
        message = query.message
        if message is None:
            await query.answer()
            return
        session = self._session(user.id)
        if session.awaiting != "pick" or not session.moments:
            await query.answer()
            await message.answer(text.STALE)
            return
        session.list_message_id = message.message_id
        data = query.data or ""
        if data == "mom:go":
            if not session.selected:
                await query.answer(text.NONE_SELECTED)
                return
            await query.answer()
            chosen = [session.moments[index] for index in session.selected if 0 <= index < len(session.moments)]
            chosen.sort(key=lambda item: item.start)
            if not chosen:
                await message.answer(text.NONE_SELECTED)
                return
            session.ranges = tuple(TimeRange(item.start, item.end) for item in chosen)
            session.moments = ()
            session.selected = set()
            session.moment_page = 0
            session.awaiting = None
            session.generation += 1
            generation = session.generation
            await self.queue.submit(lambda: self._dispatch_ranges(user.id, message.chat.id, generation))
            return
        if data == "mom:more":
            if (session.moment_page + 1) * PAGE_SIZE >= len(session.moments):
                await query.answer(text.NO_MORE)
                return
            await query.answer()
            session.moment_page += 1
            await self._show_moments(message.chat.id, session)
            return
        if data == "mom:back":
            if session.moment_page <= 0:
                await query.answer()
                return
            await query.answer()
            session.moment_page -= 1
            await self._show_moments(message.chat.id, session)
            return
        await query.answer()
        try:
            index = int(data.split(":", 1)[1])
        except ValueError:
            await message.answer(text.STALE)
            return
        if index < 0 or index >= len(session.moments):
            await message.answer(text.STALE)
            return
        if index in session.selected:
            session.selected.remove(index)
        else:
            session.selected.add(index)
        await self._show_moments(message.chat.id, session)

    async def on_crop_choice(self, query: CallbackQuery) -> None:
        user = query.from_user
        if user is None or user.id not in self.settings.allowed_user_ids:
            await query.answer(text.ACCESS)
            return
        await query.answer()
        message = query.message
        if message is None:
            return
        session = self._session(user.id)
        if session.awaiting != "crop" or not session.ranges:
            await message.answer(text.STALE)
            return
        action = (query.data or "").split(":", 1)[-1]
        session.awaiting = None
        session.generation += 1
        generation = session.generation
        proposal = session.proposal
        if action == "off":
            await message.answer(text.NO_WEBCAM)
            await self._enqueue_renders(user.id, message.chat.id, generation, Crop(0, 0, 0, 0, no_webcam=True), True)
            return
        if proposal is None:
            await message.answer(text.BAD_CROP)
            return
        if proposal.no_webcam:
            if session.channel:
                self.presets.set(session.channel, proposal)
            session.no_webcam = True
            await message.answer(text.NO_WEBCAM)
            await self._enqueue_renders(user.id, message.chat.id, generation, proposal, True)
            return
        if not session.channel or not self._crop_fits(proposal):
            await message.answer(text.BAD_CROP)
            return
        self.presets.set(session.channel, proposal)
        await message.answer(text.crop_saved(session.channel or "", proposal.x, proposal.y, proposal.w, proposal.h))
        session.no_webcam = False
        await self._enqueue_renders(user.id, message.chat.id, generation, proposal, False)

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
        self._release_edit(session, "cancel")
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
        session.moments = ()
        session.moment_page = 0
        session.selected = set()
        session.list_message_id = None
        session.proposal = None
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
            clamped = self._prepare_ranges(session)
            clips, windows = split_request(clamped, self.settings.max_clip_seconds)
            if windows:
                await self._job_propose(user_id, chat_id, generation, windows)
                return
            session.ranges = clips
            self._validate_ranges(session)
            await self._dispatch_ranges(user_id, chat_id, generation)
        except Exception as exc:
            logger.exception("request failed")
            await self._fail(chat_id, exc)

    def _prepare_ranges(self, session: Session) -> tuple[TimeRange, ...]:
        try:
            clamped = clamp_ranges(session.ranges, session.vod_duration)
        except ValueError as exc:
            raise ClipError(text.say("диапазон за концом VOD")) from exc
        for item in clamped:
            if item.duration < 0.4:
                raise ClipError(text.say("слишком короткий фрагмент"))
        return clamped

    def _validate_ranges(self, session: Session) -> None:
        for item in session.ranges:
            if item.duration > self.settings.max_clip_seconds:
                raise ClipError(text.say(f"фрагмент длиннее {int(self.settings.max_clip_seconds)} с"))
            if item.duration < 0.4:
                raise ClipError(text.say("слишком короткий фрагмент"))
            if session.vod_duration and item.end > session.vod_duration + 1:
                raise ClipError(text.say("диапазон за концом VOD"))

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
        end = session.ranges[0].end
        if end - start > 8:
            end = start + 8
        if end - start < 1.5:
            end = start + 1.5
        if session.vod_duration and end > session.vod_duration:
            end = max(start + 0.4, session.vod_duration)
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
            preview = await self._preview_guess(section.path, work)
            if not self._alive(user_id, generation):
                return
            session.src_w = info.width
            session.src_h = info.height
            proposal = preview[1]
            if proposal is not None and not proposal.no_webcam:
                proposal = Crop(proposal.x, proposal.y, proposal.w, proposal.h, info.width, info.height)
            session.proposal = proposal
            session.awaiting = "crop"
            await self.bot.send_photo(
                chat_id,
                FSInputFile(preview[0]),
                caption=text.crop_prompt(session.channel or "", info.width, info.height, preview[2]),
                reply_markup=_crop_keyboard(),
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
        if session.pending_event is not None:
            self._release_edit(session, "cancel")
        overlay = resolve_overlay(session.overlay, self.prefs.overlay(user_id), self.settings.overlay_default)
        total = len(session.ranges)
        for index, item in enumerate(session.ranges, start=1):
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
            job_id = self.jobs.save(user_id, chat_id, "clip", clip_payload(spec))
            status = await self._open_status(
                chat_id,
                index,
                total,
                spec.channel,
                spec.start,
                spec.end,
                job_id=job_id,
            )
            if status is not None:
                status.task = asyncio.create_task(status.clock())
            await self._submit_tracked(
                job_id,
                lambda spec=spec, status=status, user_id=user_id, generation=generation: self._job_render(
                    chat_id,
                    spec,
                    status,
                    user_id,
                    generation,
                ),
            )

    async def _open_status(
        self,
        chat_id: int,
        index: int,
        total: int,
        channel: str,
        start: float,
        end: float,
        *,
        title: str | None = None,
        stages: tuple[tuple[str, str], ...] | None = None,
        percent_keys: frozenset[str] | None = None,
        stage: str = "queue",
        job_id: str | None = None,
    ) -> ClipStatus | None:
        start_text = format_hms(start)
        end_text = format_hms(end)
        body = format_status(
            index=index,
            total=max(total, 1),
            channel=channel,
            start=start_text,
            end=end_text,
            elapsed=0,
            stage=stage,
            title=title,
            stages=stages,
            percent_keys=percent_keys,
        )
        markup = _restart_keyboard(job_id) if job_id else None
        try:
            message = await self.bot.send_message(chat_id, body, parse_mode="HTML", reply_markup=markup)
        except Exception:
            logger.exception("status send failed")
            return None
        return ClipStatus(
            self.bot,
            chat_id,
            message.message_id,
            index,
            max(total, 1),
            channel,
            start_text,
            end_text,
            title=title,
            stages=stages,
            percent_keys=percent_keys,
            stage=stage,
            gate=self._edit_gate(chat_id),
            markup=markup,
        )

    async def _preview_guess(self, source: Path, work: Path) -> tuple[Path, Crop | None, str | None]:
        dest = work / "preview.jpg"
        try:
            paths = await asyncio.to_thread(extract_frames, self.ffmpeg, source, work / "frames", 8)
            frames = await asyncio.to_thread(load_frames, paths)
            guess = await asyncio.to_thread(detect_webcam, frames, model=model_path(self.settings.root))
        except Exception:
            logger.exception("webcam detect failed")
            frame = work / "frame.jpg"
            await asyncio.to_thread(extract_frame, self.ffmpeg, source, frame, 0.2)
            return frame, None, None
        if not frames:
            frame = work / "frame.jpg"
            await asyncio.to_thread(extract_frame, self.ffmpeg, source, frame, 0.2)
            return frame, None, None
        shown = frames[len(frames) // 2]
        height, width = shown.shape[:2]
        proposal = None
        label = None
        if guess.no_webcam:
            proposal = Crop(0, 0, 0, 0, width, height, no_webcam=True)
            label = guess.label()
        else:
            proposal = Crop(guess.x, guess.y, guess.w, guess.h, width, height)
            label = guess.label()
        await asyncio.to_thread(save_preview, shown, guess, dest)
        return dest, proposal, label

    def _release_edit(self, session: Session, decision: str) -> None:
        session.pending_decision = decision
        event = session.pending_event
        if event is not None and not event.is_set():
            event.set()

    async def _approve_edit(
        self,
        user_id: int,
        chat_id: int,
        generation: int | None,
        plan: EditPlan,
        duration: float,
        status: ClipStatus | None,
    ) -> EditPlan | None:
        session = self._session(user_id)
        if generation is not None and not self._alive(user_id, generation):
            if status is not None and not status.closed:
                await status.finish(text.CANCELLED)
            return None
        event = asyncio.Event()
        session.pending_plan = plan
        session.pending_event = event
        session.pending_decision = ""
        session.pending_duration = duration
        session.awaiting = None
        await self.bot.send_message(chat_id, approval_text(plan), reply_markup=_edit_keyboard())
        if status is not None:
            await status.edit("render", None, "жду решение")
        deadline = time.monotonic() + 15 * 60
        decision = ""
        approved: EditPlan | None = None
        try:
            while time.monotonic() < deadline:
                if generation is not None and not self._alive(user_id, generation):
                    decision = "cancel"
                    break
                if event.is_set():
                    decision = session.pending_decision or "cancel"
                    break
                try:
                    await asyncio.wait_for(event.wait(), 1)
                except TimeoutError:
                    continue
            else:
                decision = "timeout"
            if decision == "go" and isinstance(session.pending_plan, EditPlan):
                approved = session.pending_plan
        finally:
            if session.pending_event is event:
                session.pending_plan = None
                session.pending_event = None
                session.pending_decision = ""
                if session.awaiting in {"edit-title", "edit-hook"}:
                    session.awaiting = None
        if approved is not None:
            return approved
        if status is not None and not status.closed:
            line = text.APPROVE_TIMEOUT if decision == "timeout" else text.CANCELLED
            await status.finish(line)
        return None

    async def on_edit(self, query: CallbackQuery) -> None:
        user = query.from_user
        if user is None or user.id not in self.settings.allowed_user_ids:
            await query.answer(text.ACCESS)
            return
        session = self._session(user.id)
        if session.pending_plan is None or session.pending_event is None:
            await query.answer(text.STALE)
            return
        action = (query.data or "").split(":", 1)[-1]
        message = query.message
        if action == "go":
            session.pending_decision = "go"
            session.pending_event.set()
            await query.answer(text.SHOOT)
            return
        if action == "title":
            session.awaiting = "edit-title"
            await query.answer()
            if message is not None:
                await message.answer(text.APPROVE_TITLE)
            return
        if action == "hook":
            session.awaiting = "edit-hook"
            await query.answer()
            if message is not None:
                await message.answer(text.APPROVE_HOOK)
            return
        await query.answer(text.STALE)

    async def _job_render(
        self,
        chat_id: int,
        spec: ClipSpec,
        status: ClipStatus | None = None,
        user_id: int | None = None,
        generation: int | None = None,
    ) -> None:
        work = Path(tempfile.mkdtemp(prefix="clip-", dir=self.settings.temp_dir))
        loop = asyncio.get_running_loop()

        def on_stage(stage: str, percent: float | None = None, detail: str | None = None) -> None:
            if status is None:
                return
            future = asyncio.run_coroutine_threadsafe(status.edit(stage, percent, detail), loop)

            def _done(item: asyncio.Future) -> None:
                if item.cancelled():
                    return
                exc = item.exception()
                if exc is not None:
                    logger.warning("status: %s", exc)

            future.add_done_callback(_done)

        error: BaseException | None = None
        plan = None
        try:
            if user_id is None:
                raise ClipError("нет сессии")
            prepared = await asyncio.to_thread(prepare_clip, spec, self.settings, work, self.ffmpeg, on_stage)
            if resolve_hookcheck(self.prefs.hookcheck(user_id)):
                plan = await self._approve_edit(
                    user_id,
                    chat_id,
                    generation,
                    prepared.plan,
                    prepared.duration,
                    status,
                )
            else:
                plan = prepared.plan
            if plan is not None:
                path = await asyncio.to_thread(
                    render_source,
                    ffmpeg=self.ffmpeg,
                    source=prepared.source,
                    src_w=prepared.src_w,
                    src_h=prepared.src_h,
                    has_audio=prepared.has_audio,
                    trim_start=prepared.trim_start,
                    duration=prepared.duration,
                    crop=None if spec.no_webcam else spec.crop,
                    overlay=spec.overlay,
                    settings=self.settings,
                    work=work,
                    title=spec.channel,
                    words=prepared.words,
                    plan=plan,
                    retime=True,
                    on_stage=on_stage,
                )
                if status is not None:
                    await status.edit("upload", None)
                try:
                    frames = inspect_qa_frames(work)
                except Exception:
                    logger.warning("qa frame check failed", exc_info=True)
                    frames = []
                caption = text.say(f"{spec.channel} {format_hms(spec.start)}–{format_hms(spec.end)}", emoji="🎬")
                markup = _yt_ask_keyboard() if self._youtube_configured() else None
                sent = await publish_finished(
                    self.bot,
                    chat_id,
                    path,
                    caption=caption,
                    duration=max(1, int(round(plan.duration))),
                    markup=markup,
                )
                if status is not None and not status.closed:
                    await status.finish()
                if markup is not None:
                    try:
                        self.clips.remember(
                            sent.message_id,
                            path,
                            spec.channel,
                            spec.start,
                            spec.end,
                            spec.vod_id,
                            plan.title,
                        )
                    except OSError:
                        logger.exception("keep clip failed")
                        with contextlib.suppress(Exception):
                            await self.bot.edit_message_reply_markup(
                                chat_id=chat_id,
                                message_id=sent.message_id,
                                reply_markup=None,
                            )
                await deliver_qa_frames(
                    self.bot,
                    chat_id,
                    frames,
                    send_frames=resolve_qaframes(self.prefs.qaframes(user_id)),
                )
        except Exception as exc:
            logger.exception("render failed")
            error = exc
        if error is not None:
            if status is not None and not status.closed:
                await status.fail(public_error(error))
            else:
                await self._fail(chat_id, error)
        if status is not None and status.task is not None:
            status.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await status.task
        shutil.rmtree(work, ignore_errors=True)

    async def _adjust_moment(self, message: Message, session: Session, adjustment: tuple[int, int, int]) -> None:
        number, start_delta, end_delta = adjustment
        index = adjust_index(number, session.moment_page, len(session.moments))
        if index is None:
            await message.answer(text.BAD_MOMENT)
            return
        updated = list(session.moments)
        updated[index] = shift_moment(
            updated[index],
            start_delta,
            end_delta,
            session.vod_duration,
            max_len=self.settings.max_clip_seconds,
        )
        session.moments = tuple(updated)
        await self._show_moments(message.chat.id, session)

    async def _show_moments(self, chat_id: int, session: Session) -> None:
        body = f"{text.PICK}\n{format_moments(session.vod_id or '', session.moments, session.moment_page, session.selected)}"
        markup = _moment_keyboard(len(session.moments), session.moment_page, session.selected)
        message_id = session.list_message_id
        if message_id is not None:
            try:
                await self.bot.edit_message_text(
                    body,
                    chat_id=chat_id,
                    message_id=message_id,
                    reply_markup=markup,
                    disable_web_page_preview=True,
                )
                return
            except Exception as exc:
                if "not modified" in str(exc).lower():
                    return
                logger.warning("moment list edit failed: %s", exc)
        sent = await self.bot.send_message(
            chat_id,
            body,
            reply_markup=markup,
            disable_web_page_preview=True,
        )
        session.list_message_id = sent.message_id

    async def _job_propose(
        self,
        user_id: int,
        chat_id: int,
        generation: int,
        windows: tuple[TimeRange, ...] | None = None,
    ) -> None:
        session = self.sessions[user_id]
        vod_id = session.vod_id or ""
        duration = session.vod_duration
        channel = session.channel or ""
        window_pairs = None if not windows else [(item.start, item.end) for item in windows]
        title = text.moments_title(channel)
        job_id = self.jobs.save(
            user_id,
            chat_id,
            "suggest",
            {
                "url": session.vod_url or "",
                "vod_id": vod_id,
                "channel": channel,
                "duration": duration,
                "windows": window_pairs,
            },
        )
        self._running.add(job_id)
        try:
            status = await self._open_status(
                chat_id,
                1,
                1,
                channel,
                0,
                duration,
                title=title,
                stages=SUGGEST_STAGES,
                percent_keys=frozenset({"clips", "chat"}),
                stage="clips",
                job_id=job_id,
            )
        except Exception:
            self._running.discard(job_id)
            raise
        if status is not None:
            status.task = asyncio.create_task(status.clock())
        loop = asyncio.get_running_loop()

        def report(
            stage: str,
            percent: float | None = None,
            detail: str | None = None,
            force: bool = False,
        ) -> None:
            if status is None:
                return
            future = asyncio.run_coroutine_threadsafe(status.edit(stage, percent, detail, force=force), loop)

            def _done(item: asyncio.Future) -> None:
                if item.cancelled():
                    return
                exc = item.exception()
                if exc is not None:
                    logger.warning("status: %s", exc)

            future.add_done_callback(_done)

        def collect() -> tuple[list[Moment], bool]:
            spans = segment_spans(duration, window_pairs)
            cached = [
                span
                for span in spans
                if read_segment_cache(segment_cache_path(self.settings.data_dir, vod_id, span[0], span[1]), vod_id, span[0], span[1])
                is not None
            ]
            clips: list = []
            clips_failed = False
            if len(cached) < len(spans):
                report("clips", None)
                try:
                    clips = download_clips(vod_id, on_page=lambda _page: report("clips", None))
                except Exception:
                    logger.warning("viewer clips failed", exc_info=True)
                    clips_failed = True
            chat_ok = False
            failed_spans: set[tuple[float, float]] = set()
            span_index = {span: index for index, span in enumerate(spans, start=1)}

            def fetch_messages(start: float, end: float) -> list:
                nonlocal chat_ok
                index = span_index[(start, end)]
                report("chat", detail=chat_progress(start, duration, index, len(spans)), force=True)
                last_report = 0.0

                def on_offset(offset: int) -> None:
                    nonlocal last_report
                    now = time.monotonic()
                    if now - last_report < 2 and offset < end:
                        return
                    last_report = now
                    report("chat", detail=chat_progress(min(offset, end), duration, index, len(spans)))

                try:
                    messages = download_chat(
                        vod_id,
                        int(start),
                        max(int(start) + 1, math.ceil(end)),
                        on_offset=on_offset,
                    )
                except Exception:
                    logger.warning("chat segment failed", exc_info=True)
                    failed_spans.add((start, end))
                    return []
                chat_ok = True
                return messages

            def cache_get(start: float, end: float) -> list[Moment] | None:
                return read_segment_cache(
                    segment_cache_path(self.settings.data_dir, vod_id, start, end),
                    vod_id,
                    start,
                    end,
                )

            def cache_put(start: float, end: float, found: list[Moment]) -> None:
                if (start, end) in failed_spans and not found:
                    return
                try:
                    write_segment_cache(
                        segment_cache_path(self.settings.data_dir, vod_id, start, end),
                        vod_id,
                        start,
                        end,
                        found,
                    )
                except OSError:
                    logger.warning("segment cache write failed", exc_info=True)

            moments = gather_moments(
                duration,
                spans,
                clips,
                fetch_messages,
                cache_get=cache_get,
                cache_put=cache_put,
            )
            report("rank", None)
            failed = bool(spans) and clips_failed and not chat_ok and len(cached) == 0
            return moments, failed

        try:
            moments, failed = await asyncio.to_thread(collect)
        except Exception as exc:
            logger.exception("suggest failed")
            if status is not None and not status.closed:
                await status.fail(public_error(exc))
            else:
                await self._fail(chat_id, exc)
            failed = True
            moments = []
        finally:
            self._running.discard(job_id)
            if status is not None and status.task is not None:
                status.task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await status.task
        if not self._alive(user_id, generation):
            if status is not None and not status.closed:
                await status.finish(text.CANCELLED)
            return
        if not moments:
            if status is not None and not status.closed:
                if failed:
                    await status.fail(text.NO_MOMENTS)
                else:
                    await status.finish(text.NO_PEAKS)
            elif not failed:
                await self.bot.send_message(chat_id, text.NO_PEAKS)
            return
        if status is not None and not status.closed:
            await status.finish()
        session = self.sessions[user_id]
        session.moments = tuple(moments)
        session.moment_page = 0
        session.selected = set()
        session.list_message_id = None
        session.awaiting = "pick"
        await self._show_moments(chat_id, session)

    async def on_youtube_button(self, query: CallbackQuery) -> None:
        user = query.from_user
        if user is None or user.id not in self.settings.allowed_user_ids:
            await query.answer(text.ACCESS)
            return
        message = query.message
        if message is None:
            await query.answer()
            return
        action = parse_youtube_callback(query.data or "", message.message_id)
        if action is None:
            await query.answer()
            return
        if action.kind == "go" and action.message_id in self._yt_busy:
            await query.answer(text.YT_BUSY)
            return
        session = self._session(user.id)
        clip = self.clips.get(action.message_id)
        draft = YoutubeDraft(session.yt_message_id, session.yt_title, session.awaiting == "yt-title")
        next_draft, event, payload = apply_callback(action, draft, clip)
        await query.answer()
        if event == "missing":
            await message.answer(text.YT_MISSING)
            return
        if event == "stale":
            await message.answer(text.STALE)
            return
        if event == "rename":
            session.yt_message_id = next_draft.message_id
            session.yt_title = next_draft.title
            session.awaiting = "yt-title"
            await message.answer(text.YT_NEED_TITLE)
            return
        if event == "cancel":
            session.yt_message_id = None
            session.yt_title = ""
            if session.awaiting == "yt-title":
                session.awaiting = None
            await message.answer(text.CANCELLED)
            return
        if event == "prompt" and next_draft.message_id is not None:
            session.yt_message_id = next_draft.message_id
            session.yt_title = next_draft.title
            if session.awaiting == "yt-title":
                session.awaiting = None
            await message.answer(payload, reply_markup=_yt_confirm_keyboard(next_draft.message_id))
            return
        if event != "upload" or clip is None:
            await message.answer(text.STALE)
            return
        session.yt_message_id = None
        session.yt_title = ""
        if session.awaiting == "yt-title":
            session.awaiting = None
        message_id = action.message_id
        self._yt_busy.add(message_id)
        payload_job = {
            "path": clip.path,
            "title": payload,
            "channel": clip.channel,
            "start": clip.start,
            "end": clip.end,
            "vod_id": clip.vod_id,
            "clip_message_id": message_id,
        }
        job_id = self.jobs.save(user.id, message.chat.id, "youtube", payload_job)
        try:
            status = await self._open_status(
                message.chat.id,
                1,
                1,
                clip.channel,
                clip.start,
                clip.end,
                title="YouTube",
                stages=YOUTUBE_STAGES,
                percent_keys=frozenset({"upload"}),
                stage="queue",
                job_id=job_id,
            )
        except Exception:
            self._yt_busy.discard(message_id)
            raise
        if status is not None:
            status.task = asyncio.create_task(status.clock())
        path = Path(clip.path)
        title = payload
        chat_id = message.chat.id
        description = build_description(channel=clip.channel, vod_id=clip.vod_id, start=clip.start)
        tags = build_tags(clip.channel)

        async def job() -> None:
            await self._job_youtube(chat_id, message_id, path, title, status, description, tags)

        try:
            await self._submit_tracked(job_id, job)
        except Exception:
            self._yt_busy.discard(message_id)
            if status is not None and status.task is not None:
                status.task.cancel()
            raise

    async def _job_youtube(
        self,
        chat_id: int,
        message_id: int,
        path: Path,
        title: str,
        status: ClipStatus | None,
        description: str = "",
        tags: list[str] | None = None,
    ) -> None:
        loop = asyncio.get_running_loop()

        def on_progress(percent: float) -> None:
            if status is None:
                return
            future = asyncio.run_coroutine_threadsafe(status.edit("upload", percent), loop)

            def _done(item: asyncio.Future) -> None:
                if item.cancelled():
                    return
                exc = item.exception()
                if exc is not None:
                    logger.warning("status: %s", exc)

            future.add_done_callback(_done)

        error: BaseException | None = None
        video_id = ""
        try:
            if status is not None:
                await status.edit("upload", 0, force=True)
            if not path.is_file():
                raise ClipError(text.YT_MISSING)
            credentials = await asyncio.to_thread(load_credentials, self.settings.youtube_token_path)
            video_id = await asyncio.to_thread(
                upload_video,
                path,
                title,
                self.settings.youtube_privacy,
                credentials,
                on_progress,
                description=description,
                tags=tags,
            )
        except Exception as exc:
            logger.exception("youtube upload failed")
            error = exc
        try:
            if error is None:
                if status is not None:
                    await status.finish()
                await self.bot.send_message(
                    chat_id,
                    f"Ссылки на ролик ▶️\n{shorts_link(video_id)}\n{studio_link(video_id)}",
                    disable_web_page_preview=True,
                )
                self.clips.forget(message_id)
                with contextlib.suppress(Exception):
                    await self.bot.edit_message_reply_markup(
                        chat_id=chat_id,
                        message_id=message_id,
                        reply_markup=None,
                    )
            elif status is not None and not status.closed:
                await status.fail(youtube_error(error))
            else:
                await self.bot.send_message(chat_id, text.say(youtube_error(error), emoji="❌"))
        except Exception:
            logger.exception("failed to report youtube result")
        finally:
            if status is not None and status.task is not None:
                status.task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await status.task
            self._yt_busy.discard(message_id)

    async def _submit_tracked(self, job_id: str, factory) -> None:
        self._running.add(job_id)

        async def wrapped() -> None:
            try:
                await factory()
            finally:
                self._running.discard(job_id)

        try:
            await self.queue.submit(lambda: wrapped())
        except Exception:
            self._running.discard(job_id)
            raise

    async def on_restart(self, query: CallbackQuery) -> None:
        user = query.from_user
        if user is None or user.id not in self.settings.allowed_user_ids:
            await query.answer(text.ACCESS)
            return
        job_id = parse_restart(query.data or "")
        job = self.jobs.get(job_id) if job_id else None
        if job is None:
            await query.answer(text.STALE)
            return
        if job.user_id != user.id:
            await query.answer(text.ACCESS)
            return
        if job.id in self._running:
            await query.answer(text.ALREADY_RUNNING)
            return
        await query.answer(text.RESTARTED)
        await self._submit_tracked(job.id, lambda job=job: self._replay(job))

    async def _replay(self, job: SavedJob) -> None:
        if job.kind == "clip":
            await self._replay_clip(job)
            return
        if job.kind == "suggest":
            await self._replay_suggest(job)
            return
        if job.kind == "youtube":
            await self._replay_youtube(job)

    async def _replay_clip(self, job: SavedJob) -> None:
        spec = clip_from_payload(job.payload)
        new_id = self.jobs.save(job.user_id, job.chat_id, "clip", dict(job.payload))
        self._running.add(new_id)
        status = None
        try:
            status = await self._open_status(job.chat_id, 1, 1, spec.channel, spec.start, spec.end, job_id=new_id)
            if status is not None:
                status.task = asyncio.create_task(status.clock())
            await self._job_render(job.chat_id, spec, status, job.user_id, None)
        finally:
            self._running.discard(new_id)

    async def _replay_suggest(self, job: SavedJob) -> None:
        session = self._session(job.user_id)
        session.generation += 1
        generation = session.generation
        payload = job.payload
        session.vod_url = str(payload.get("url") or "")
        session.vod_id = str(payload.get("vod_id") or "")
        session.channel = str(payload.get("channel") or "") or None
        session.vod_duration = float(payload.get("duration") or 0)
        raw = payload.get("windows")
        windows = None
        if isinstance(raw, list) and raw:
            windows = tuple(TimeRange(float(item[0]), float(item[1])) for item in raw)
        await self._job_propose(job.user_id, job.chat_id, generation, windows)

    async def _replay_youtube(self, job: SavedJob) -> None:
        payload = job.payload
        path = Path(str(payload.get("path") or ""))
        title = str(payload.get("title") or "")
        channel = str(payload.get("channel") or "")
        start = float(payload.get("start") or 0)
        end = float(payload.get("end") or 0)
        vod_id = str(payload.get("vod_id") or "")
        clip_message_id = int(payload.get("clip_message_id") or 0)
        description = build_description(channel=channel, vod_id=vod_id, start=start)
        tags = build_tags(channel)
        new_id = self.jobs.save(job.user_id, job.chat_id, "youtube", dict(payload))
        self._running.add(new_id)
        self._yt_busy.add(clip_message_id)
        status = None
        try:
            status = await self._open_status(
                job.chat_id,
                1,
                1,
                channel,
                start,
                end,
                title="YouTube",
                stages=YOUTUBE_STAGES,
                percent_keys=frozenset({"upload"}),
                stage="queue",
                job_id=new_id,
            )
            if status is not None:
                status.task = asyncio.create_task(status.clock())
            await self._job_youtube(job.chat_id, clip_message_id, path, title, status, description, tags)
        finally:
            self._running.discard(new_id)
            self._yt_busy.discard(clip_message_id)

    async def _fail(self, chat_id: int, exc: BaseException) -> None:
        try:
            await self.bot.send_message(chat_id, text.say(public_error(exc), emoji="❌"))
        except Exception:
            logger.exception("failed to report error")
