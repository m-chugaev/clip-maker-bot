from __future__ import annotations

import html
import re

STAGES: tuple[tuple[str, str], ...] = (
    ("queue", "⏳ в очереди"),
    ("download", "📥 скачиваю кусок"),
    ("speech", "🎙 распознаю речь"),
    ("render", "🎬 монтаж"),
    ("upload", "📤 отправляю"),
)

_OUT_TIME = re.compile(r"^out_time=(\d+):(\d\d):(\d\d(?:\.\d+)?)$")
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
BAR_WIDTH = 8


class EditThrottle:
    def __init__(self, interval: float = 2.5) -> None:
        self.interval = interval
        self.last = -1e9

    def allow(self, now: float, force: bool = False) -> bool:
        if force or now - self.last >= self.interval:
            self.last = now
            return True
        return False


class ChatEditGate:
    def __init__(self, interval: float = 5.0) -> None:
        self.interval = interval
        self.last = -1e9
        self.blocked_until = 0.0
        self.sent: dict[int, str] = {}
        self.pending: dict[int, str] = {}
        self.tasks: set[object] = set()

    def block(self, now: float, retry_after: float) -> None:
        self.blocked_until = max(self.blocked_until, now + max(0.0, retry_after))

    def claim(self, now: float, message_id: int, text: str) -> str:
        if now < self.blocked_until:
            return "blocked"
        if self.sent.get(message_id) == text:
            return "same"
        if now - self.last < self.interval:
            return "wait"
        return self._reserve(now, message_id, text)

    def claim_final(self, now: float, message_id: int, text: str) -> str:
        if now < self.blocked_until:
            return "blocked"
        if self.sent.get(message_id) == text:
            return "same"
        return self._reserve(now, message_id, text)

    def _reserve(self, now: float, message_id: int, text: str) -> str:
        self.last = now
        self.pending[message_id] = text
        return "send"

    def commit(self, message_id: int) -> None:
        if message_id in self.pending:
            self.sent[message_id] = self.pending.pop(message_id)

    def rollback(self, message_id: int) -> None:
        self.pending.pop(message_id, None)

    def track(self, task: object) -> None:
        self.tasks.add(task)
        done = getattr(task, "add_done_callback", None)
        if done is not None:
            done(self.tasks.discard)


def progress_bar(percent: float, width: int = BAR_WIDTH) -> str:
    pct = max(0.0, min(100.0, percent))
    filled = int(round(width * pct / 100))
    if pct >= 100:
        filled = width
    elif pct > 0 and filled == 0:
        filled = 1
    elif pct < 100 and filled == width:
        filled = width - 1
    return f"{'▓' * filled}{'░' * (width - filled)} {int(round(pct))}%"


def format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def format_status(
    *,
    index: int,
    total: int,
    channel: str,
    start: str,
    end: str,
    elapsed: float,
    stage: str,
    percent: float | None = None,
    title: str | None = None,
    stages: tuple[tuple[str, str], ...] | None = None,
    percent_keys: frozenset[str] | None = None,
    detail: str | None = None,
) -> str:
    board = stages or STAGES
    current = {key: position for position, (key, _label) in enumerate(board)}.get(stage, 0)
    if title:
        header = f"{html.escape(title)} · {format_elapsed(elapsed)}"
    else:
        header = (
            f"Клип {index}/{total} · {html.escape(channel)} · {start}–{end} · {format_elapsed(elapsed)}"
        )
    bars = percent_keys if percent_keys is not None else frozenset({"download", "render"})
    lines = [header]
    for position, (key, label) in enumerate(board):
        extra = ""
        if key == stage and percent is not None and key in bars:
            extra = " " + progress_bar(percent)
        if key == stage and detail:
            shown = html.escape(detail)
            extra = f"{extra} {shown}" if extra else f": {shown}"
        if position < current:
            lines.append(f"✅ {label}")
        elif position == current:
            lines.append(f"<b>{label}{extra}</b>")
        else:
            lines.append(label)
    return "\n".join(lines)


def format_done(
    *,
    index: int,
    total: int,
    channel: str,
    start: str,
    end: str,
    title: str | None = None,
    line: str = "Готово ✅",
) -> str:
    if title:
        header = html.escape(title)
        if header[:1].isalpha():
            header = header[0].upper() + header[1:]
    else:
        header = f"Клип {index}/{total} · {html.escape(channel)} · {start}–{end}"
    return f"{header}\n{line}"


def format_failure(
    *,
    index: int,
    total: int,
    channel: str,
    start: str,
    end: str,
    reason: str,
    title: str | None = None,
) -> str:
    if title:
        header = html.escape(title)
    else:
        header = f"Клип {index}/{total} · {html.escape(channel)} · {start}–{end}"
    return f"{header}\n❌ {html.escape(reason)}"


def parse_ffmpeg_progress_line(line: str) -> float | None:
    text = line.strip()
    match = _OUT_TIME.match(text)
    if match:
        return int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))
    if text.startswith("out_time_us="):
        return _number_after(text, 1_000_000)
    if text.startswith("out_time_ms="):
        return _number_after(text, 1_000_000)
    return None


def clip_percent(out_seconds: float, duration: float) -> float:
    if duration <= 0:
        return 0.0
    return max(0.0, min(100.0, 100.0 * out_seconds / duration))


def parse_ytdlp_percent(line: str) -> float | None:
    if re.search(r"NA\s*%", line, re.IGNORECASE):
        return None
    match = _PERCENT.search(line)
    if not match:
        return None
    value = float(match.group(1))
    if value > 100:
        return None
    return value


def _number_after(text: str, divisor: float) -> float | None:
    raw = text.split("=", 1)[1].strip()
    try:
        return int(raw) / divisor
    except ValueError:
        return None
