from __future__ import annotations

import re
from dataclasses import dataclass

from clipmaker.swears import SWEAR_WORDS

EDGE_PUNCT = r'["“”\'‘’\[\](){}<>,.?!:;…]+'
HEADER = """[Script Info]
Title: {title}
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,Anton,72,&H00FFFFFF,&H0000FFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0.5,0,1,6,2,8,48,48,728,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
YELLOW = "{{\\c&H0000FFFF&\\3c&H00000000&}}{word}{{\\c&H00FFFFFF&}}"
MAX_WORDS = 3
PHRASE_GAP = 0.45
LAST_WORD_PAD = 0.15
HOOK_MARGIN = 816
HOOK_SECONDS = 3.0
_LINE_END = {"the", "a", "of"}


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    word: str


def ass_time(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    centiseconds = int(round(seconds * 100))
    hours, rem = divmod(centiseconds, 360000)
    minutes, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def clean_word(token: str) -> str:
    return (
        (token or "")
        .replace("{", "")
        .replace("}", "")
        .replace("\\", "")
        .replace("<", "")
        .replace(">", "")
        .replace("\n", " ")
        .strip()
    )


def _normalize_core(core: str) -> str:
    return core.lower().replace("'", "").replace("’", "")


def _censor_core(core: str) -> str:
    if not core:
        return core
    parts = re.split(r"([-/])", core)
    changed = False
    out: list[str] = []
    for part in parts:
        if part in "-/":
            out.append(part)
            continue
        if _normalize_core(part) in SWEAR_WORDS:
            out.append("***")
            changed = True
        else:
            out.append(part)
    if changed:
        return "".join(out)
    if _normalize_core(core) in SWEAR_WORDS:
        return "***"
    return core


def censor_word(token: str) -> str:
    if not token:
        return token
    match = re.match(rf"^(?P<lead>{EDGE_PUNCT})?(?P<core>.*?)(?P<tail>{EDGE_PUNCT})?$", token)
    if not match:
        return _censor_core(token)
    lead = match.group("lead") or ""
    core = match.group("core") or ""
    tail = match.group("tail") or ""
    return f"{lead}{_censor_core(core)}{tail}"


def sentence_end(token: str) -> bool:
    core = token.strip("\"'”’")
    return core.endswith((".", "!", "?", "…"))


def normalize_words(words: list[Word]) -> list[Word]:
    cleaned: list[Word] = []
    for word in words:
        token = clean_word(word.word)
        if not token:
            continue
        start = max(0.0, float(word.start))
        end = max(start + 0.02, float(word.end))
        cleaned.append(Word(start, end, token))
    cleaned.sort(key=lambda item: (item.start, item.end))
    return cleaned


def chunk_words(
    words: list[Word],
    max_words: int = MAX_WORDS,
    gap: float = PHRASE_GAP,
) -> list[list[Word]]:
    chunks: list[list[Word]] = []
    current: list[Word] = []
    for word in words:
        if not current:
            current.append(word)
            continue
        pause = word.start - current[-1].end
        if pause >= gap or len(current) >= max_words or sentence_end(current[-1].word):
            chunks.append(current)
            current = [word]
        else:
            current.append(word)
    if current:
        chunks.append(current)
    return chunks


def _function_word(token: str) -> bool:
    return token.strip("\"'.,!?;:”’").casefold() in _LINE_END


def split_lines(words: list[str]) -> list[list[str]]:
    tokens = [word for word in words if word.strip()]
    lines: list[list[str]] = []
    index = 0
    while index < len(tokens):
        take = min(3, len(tokens) - index)
        while take > 1 and _function_word(tokens[index + take - 1]) and index + take < len(tokens):
            take -= 1
        lines.append(tokens[index : index + take])
        index += take
    return lines


def _highlight(token: str, active: bool) -> str:
    safe = clean_word(token)
    if not safe:
        return ""
    if active:
        return YELLOW.format(word=safe)
    return safe


def _line_text(words: list[str], active: int) -> str:
    rendered: list[str] = []
    cursor = 0
    for line in split_lines(words):
        parts = []
        for offset, token in enumerate(line):
            shown = _highlight(token, cursor + offset == active)
            if shown:
                parts.append(shown)
        if parts:
            rendered.append(" ".join(parts))
        cursor += len(line)
    return r"\N".join(rendered)


def render_ass(title: str, chunks: list[list[Word]], clip_duration: float | None) -> str:
    safe_title = clean_word(title) or "clip"
    lines = [HEADER.format(title=safe_title)]
    for index, chunk in enumerate(chunks):
        tokens = [clean_word(word.word) for word in chunk]
        next_start = chunks[index + 1][0].start if index + 1 < len(chunks) else None
        for word_index, word in enumerate(chunk):
            start = word.start
            if word_index + 1 < len(chunk):
                end = chunk[word_index + 1].start
                if end <= start:
                    end = start + 0.08
            else:
                end = word.end + LAST_WORD_PAD
                if next_start is not None:
                    end = min(end, next_start)
                if clip_duration is not None:
                    end = min(end, clip_duration)
                if end <= start:
                    end = start + 0.08
            if clip_duration is not None:
                end = min(end, clip_duration)
            text = _line_text(tokens, word_index)
            margin = HOOK_MARGIN if start < HOOK_SECONDS else 0
            lines.append(
                f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Caption,,0,0,{margin},,{text}\n"
            )
    return "".join(lines)


def build_caption_ass(words: list[Word], title: str, clip_duration: float | None) -> str:
    normalized = normalize_words(words)
    censored = [Word(word.start, word.end, censor_word(word.word)) for word in normalized]
    return render_ass(title, chunk_words(censored), clip_duration)


def quote_from_words(words: list[Word], limit: int = 6) -> str:
    tokens = [censor_word(clean_word(word.word)) for word in normalize_words(words)]
    tokens = [token for token in tokens if token]
    return " ".join(tokens[:limit])


def dialogue_spans(ass_text: str) -> list[tuple[str, str, str]]:
    spans = []
    for line in ass_text.splitlines():
        if not line.startswith("Dialogue:"):
            continue
        parts = line.split(",", 9)
        if len(parts) < 10:
            continue
        spans.append((parts[1], parts[2], parts[9]))
    return spans
