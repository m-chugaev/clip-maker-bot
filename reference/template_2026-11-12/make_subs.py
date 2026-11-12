#!/usr/bin/env python3
"""Generate Chat Explodes karaoke ASS subtitles from a clip's own audio.

Times words from the CLIP or RAW cut audio, or from a words JSON already
timed against that audio. Do not pass a long analysis MP3 plus an assumed
VOD offset: mid-file ffmpeg -ss on those MP3s, plus duration shortfalls
versus the source AAC, is what put the shipped Shorts' captions several
seconds off the picture.

Style matches Kai v2 / Chat Explodes (PlayRes 1080x1920, Anton 72, yellow
karaoke highlight, Alignment 8, MarginV 728, outline 6, shadow 2).

Profanity in the subtitle TEXT is replaced with *** (audio is never changed).
The word list is the SWEAR_WORDS set below; extend it as needed.

Examples:

  # Transcribe the trimmed clip audio (times start at 0):
  /workspace/clips/.venv/bin/python /workspace/tools/make_subs.py \\
      clip_audio.wav -o clip.ass --title "lollipop"

  # Transcribe a raw cut, keeping only the published region:
  /workspace/clips/.venv/bin/python /workspace/tools/make_subs.py \\
      clip_lollipop_raw.mp4 -o clip.ass --start 7.18 --duration 51

  # Re-time an existing transcript with a measured constant offset
  # (positive = later). Window --start/--duration first, then apply --offset:
  /workspace/clips/.venv/bin/python /workspace/tools/make_subs.py \\
      --words clip_lollipop_words.json --start 6177.18 --duration 51 \\
      --offset 8.165 -o clip.ass --title "lollipop"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Words (and common inflections / slurs) replaced in subtitle text only.
# Matching is case-insensitive. Hyphenated compounds are split and each
# part is checked, so "fuck-ass" becomes "***-***". Surrounding punctuation
# is kept ("fucking," -> "***,"). Extend this set as needed.
SWEAR_WORDS = {
    "ass",
    "asses",
    "asshole",
    "assholes",
    "asshat",
    "asshats",
    "asswipe",
    "asswipes",
    "bastard",
    "bastards",
    "bitch",
    "bitches",
    "bitchy",
    "bitching",
    "bullshit",
    "bullshits",
    "bullshitting",
    "chink",
    "chinks",
    "cock",
    "cocks",
    "cocksucker",
    "cocksuckers",
    "coon",
    "coons",
    "cum",
    "cunt",
    "cunts",
    "damn",
    "damned",
    "dammit",
    "dick",
    "dicks",
    "dickhead",
    "dickheads",
    "dumbass",
    "dumbasses",
    "dyke",
    "dykes",
    "fag",
    "fags",
    "faggot",
    "faggots",
    "fuck",
    "fucks",
    "fucked",
    "fucker",
    "fuckers",
    "fuckin",
    "fucking",
    "fuckboy",
    "fuckboys",
    "goddamn",
    "goddamned",
    "goddamnit",
    "goddammit",
    "gook",
    "gooks",
    "jackass",
    "jackasses",
    "kike",
    "kikes",
    "kys",
    "motherfucker",
    "motherfuckers",
    "motherfucking",
    "motherfuckin",
    "nigger",
    "niggers",
    "nigga",
    "niggas",
    "paki",
    "pakis",
    "piss",
    "pisses",
    "pissed",
    "pissing",
    "prick",
    "pricks",
    "pussy",
    "pussies",
    "retard",
    "retarded",
    "retards",
    "shit",
    "shits",
    "shitty",
    "shitting",
    "shitted",
    "shithead",
    "shitheads",
    "slut",
    "sluts",
    "spic",
    "spics",
    "spastic",
    "tranny",
    "trannies",
    "twat",
    "twats",
    "wank",
    "wanker",
    "wankers",
    "whore",
    "whores",
}

# Leading/trailing punctuation kept as-is around a censored core.
_EDGE_PUNCT = r'["“”\'‘’\[\](){}<>,.?!:;…]+'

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

YELLOW = r"{{\c&H0000FFFF&\3c&H00000000&}}{word}{{\c&H00FFFFFF&}}"

SAMPLE_RATE = 16000
PHRASE_GAP = 0.45
MAX_WORDS_PER_PHRASE = 8
LAST_WORD_PAD = 0.15


def ass_time(t: float) -> str:
    if t < 0:
        t = 0.0
    cs_total = int(round(t * 100))
    h, rem = divmod(cs_total, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def parse_ass_time(s: str) -> float:
    """Parse H:MM:SS.CS into seconds."""
    h, m, rest = s.split(":")
    sec, cs = rest.split(".")
    return int(h) * 3600 + int(m) * 60 + int(sec) + int(cs) / 100.0


def clean_word(w: str) -> str:
    return (w or "").replace("{", "").replace("}", "").strip()


def _normalize_core(core: str) -> str:
    return core.lower().replace("'", "").replace("’", "")


def _censor_core(core: str) -> str:
    """Replace swear cores, including hyphenated compounds, with ***."""
    if not core:
        return core
    # Split on hyphens / slashes so "fuck-ass" and "shit/fuck" are covered.
    parts = re.split(r"([-/])", core)
    out = []
    changed = False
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
    """Censor one subtitle token, preserving leading/trailing punctuation."""
    if not token:
        return token
    m = re.match(rf"^(?P<lead>{_EDGE_PUNCT})?(?P<core>.*?)(?P<tail>{_EDGE_PUNCT})?$", token)
    if not m:
        return _censor_core(token)
    lead = m.group("lead") or ""
    core = m.group("core") or ""
    tail = m.group("tail") or ""
    censored = _censor_core(core)
    return f"{lead}{censored}{tail}"


def split_lines(words: list[str]) -> list[list[int]]:
    n = len(words)
    if n <= 4:
        return [list(range(n))]
    mid = (n + 1) // 2
    return [list(range(0, mid)), list(range(mid, n))]


def phrase_text(words: list[str], hi: int) -> str:
    groups = split_lines(words)
    lines = []
    for g in groups:
        parts = []
        for i in g:
            w = clean_word(words[i])
            if not w:
                continue
            if i == hi:
                parts.append(YELLOW.format(word=w))
            else:
                parts.append(w)
        lines.append(" ".join(parts))
    return r"\N".join(lines)


def group_phrases(
    words: list[dict], gap: float = PHRASE_GAP, max_words: int = MAX_WORDS_PER_PHRASE
) -> list[list[dict]]:
    phrases: list[list[dict]] = []
    current: list[dict] = []
    for w in words:
        if not current:
            current = [w]
            continue
        pause = float(w["start"]) - float(current[-1]["end"])
        if pause >= gap or len(current) >= max_words:
            phrases.append(current)
            current = [w]
        else:
            current.append(w)
    if current:
        phrases.append(current)
    return phrases


def write_ass(path: Path, title: str, phrases: list[list[dict]], clip_dur: float | None) -> int:
    lines = [HEADER.format(title=title)]
    n_events = 0
    for pi, phrase in enumerate(phrases):
        tokens = [clean_word(w["word"]) for w in phrase]
        next_start = None
        if pi + 1 < len(phrases):
            next_start = float(phrases[pi + 1][0]["start"])
        for i, w in enumerate(phrase):
            start = float(w["start"])
            if i + 1 < len(phrase):
                end = float(phrase[i + 1]["start"])
                if end <= start:
                    end = max(float(w["end"]), start + 0.08)
            else:
                end = float(w["end"]) + LAST_WORD_PAD
                if next_start is not None:
                    end = min(end, next_start)
                if clip_dur is not None:
                    end = min(end, clip_dur)
                if end <= start:
                    end = start + 0.08
            text = phrase_text(tokens, i)
            lines.append(
                f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Caption,,0,0,0,,{text}\n"
            )
            n_events += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")
    return n_events


def load_audio_pcm(src: Path, start: float | None, duration: float | None) -> tuple[object, float]:
    """Decode to 16 kHz mono float32.

    -ss / -t are applied AFTER -i so timing follows the decoded stream,
    not an MP3 index seek. Prefer the clip/raw media over a long analysis MP3.
    """
    import numpy as np

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg not found on PATH")
    if not src.exists():
        raise SystemExit(f"audio/video not found: {src}")

    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(src)]
    # Output-side seek: accurate on MP3/AAC; do not use input-side -ss here.
    if start is not None and start > 0:
        cmd += ["-ss", f"{start:.6f}"]
    if duration is not None and duration > 0:
        cmd += ["-t", f"{duration:.6f}"]
    cmd += ["-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", "replace").strip() or "no audio decoded"
        raise SystemExit(f"ffmpeg failed to decode {src}: {err}")
    pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    dur = len(pcm) / float(SAMPLE_RATE)
    return pcm, dur


def _configure_threads() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def transcribe_pcm(
    pcm,
    model_name: str,
    language: str | None,
    beam_size: int,
    vad_filter: bool,
    condition_on_previous_text: bool,
    chunk_sec: float,
) -> list[dict]:
    """Run faster-whisper on a numpy array (do not pass a file path: current PyAV is incompatible)."""
    _configure_threads()
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise SystemExit(
            "faster-whisper is not installed in this Python.\n"
            "Run with: /workspace/clips/.venv/bin/python /workspace/tools/make_subs.py ..."
        )

    import numpy as np

    audio = np.ascontiguousarray(pcm, dtype=np.float32)
    dur = len(audio) / float(SAMPLE_RATE)
    model = WhisperModel(model_name, device="cpu", compute_type="int8")

    def run_window(samples, offset: float) -> list[dict]:
        segments, _info = model.transcribe(
            samples,
            language=language,
            beam_size=beam_size,
            word_timestamps=True,
            vad_filter=vad_filter,
            condition_on_previous_text=condition_on_previous_text,
        )
        out: list[dict] = []
        for seg in segments:
            for w in seg.words or []:
                tok = clean_word(getattr(w, "word", "") or "")
                if not tok:
                    continue
                out.append(
                    {
                        "start": float(w.start) + offset,
                        "end": float(w.end) + offset,
                        "word": tok,
                    }
                )
        return out

    words: list[dict] = []
    if chunk_sec and chunk_sec > 0 and dur > chunk_sec + 0.5:
        off = 0.0
        while off < dur - 0.05:
            end = min(dur, off + chunk_sec)
            sl = audio[int(off * SAMPLE_RATE) : int(end * SAMPLE_RATE)]
            if len(sl) < SAMPLE_RATE * 0.4:
                break
            print(f"  transcribe chunk {off:.1f}-{end:.1f}s", file=sys.stderr)
            words.extend(run_window(sl, off))
            if end >= dur:
                break
            off += chunk_sec
    else:
        words = run_window(audio, 0.0)
    return words


def load_words_json(path: Path) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    flat: list[dict] = []

    def add(w: dict) -> None:
        tok = clean_word(str(w.get("word") or w.get("text") or ""))
        if not tok:
            return
        flat.append({"start": float(w["start"]), "end": float(w["end"]), "word": tok})

    if isinstance(raw, list):
        if raw and isinstance(raw[0], dict) and "words" in raw[0]:
            for seg in raw:
                for w in seg.get("words") or []:
                    add(w)
        else:
            for w in raw:
                add(w)
    elif isinstance(raw, dict):
        if "words" in raw and raw["words"] and not raw.get("segments"):
            for w in raw["words"]:
                add(w)
        elif "segments" in raw:
            for seg in raw["segments"]:
                for w in seg.get("words") or []:
                    add(w)
        elif "words" in raw:
            for w in raw["words"]:
                add(w)
        else:
            raise SystemExit(f"unrecognized words JSON shape in {path}")
    else:
        raise SystemExit(f"unrecognized words JSON shape in {path}")
    return flat


def window_words(
    words: list[dict], start: float | None, duration: float | None
) -> list[dict]:
    win_start = start or 0.0
    win_end = (win_start + duration) if duration is not None else None
    out = []
    for w in words:
        s, e = float(w["start"]), float(w["end"])
        if e <= win_start:
            continue
        if win_end is not None and s >= win_end:
            continue
        out.append(
            {
                "start": max(0.0, s - win_start),
                "end": max(0.04, e - win_start),
                "word": w["word"],
            }
        )
    return out


def apply_offset(words: list[dict], offset: float, clip_dur: float | None) -> list[dict]:
    out = []
    for w in words:
        s = float(w["start"]) + offset
        e = float(w["end"]) + offset
        if e <= 0:
            continue
        if clip_dur is not None and s >= clip_dur:
            continue
        out.append(
            {
                "start": max(0.0, s),
                "end": min(e, clip_dur) if clip_dur is not None else max(0.04, e),
                "word": w["word"],
            }
        )
    return out


def maybe_censor_words(words: list[dict], enabled: bool) -> list[dict]:
    if not enabled:
        return words
    out = []
    for w in words:
        nw = dict(w)
        nw["word"] = censor_word(w["word"])
        out.append(nw)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="make_subs.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Build Chat Explodes karaoke ASS from a clip's audio. "
            "Transcribe the raw cut or the finished clip — not a long analysis MP3."
        ),
        epilog=(
            "Profanity: listed words in SWEAR_WORDS are replaced with *** in the "
            "ASS text only; punctuation is kept; audio is not changed. Use "
            "--no-censor to leave words intact.\n\n"
            "Timing: prefer the clip/raw media. If you already have word times from "
            "a misaligned analysis file, pass --words, window with --start/--duration, "
            "and correct the clock with --offset (seconds later)."
        ),
    )
    p.add_argument(
        "audio",
        nargs="?",
        type=Path,
        help="Clip audio or video (wav/mp4/mkv/…). Not required with --words.",
    )
    p.add_argument("-o", "--output", type=Path, help="Output .ass path (default: <audio-or-words>.ass)")
    p.add_argument("--words", type=Path, help="Existing word-timestamp JSON; skip transcription")
    p.add_argument(
        "--start",
        type=float,
        default=None,
        help=(
            "Start time in the input (seconds). For audio, applied as an accurate "
            "output-side trim so ASS times start at 0. For --words, the JSON window start."
        ),
    )
    p.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Duration in seconds to keep after --start.",
    )
    p.add_argument(
        "--offset",
        type=float,
        default=0.0,
        help="Constant seconds added to every word time after windowing (positive = later).",
    )
    p.add_argument("--model", default="small", help="faster-whisper model name (default: small)")
    p.add_argument("--language", default="en", help="Language code, or 'auto' (default: en)")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument(
        "--vad",
        action="store_true",
        help="Enable faster-whisper VAD (useful on long files; can drop short-clip speech).",
    )
    p.add_argument(
        "--chunk",
        type=float,
        default=0.0,
        metavar="SEC",
        help="Transcribe in fixed chunks of SEC seconds (0 = whole file, default).",
    )
    p.add_argument(
        "--condition-prev",
        action="store_true",
        help="Condition on previous text (off by default to limit repeat hallucinations).",
    )
    p.add_argument("--title", default=None, help="ASS Title header")
    p.add_argument(
        "--gap",
        type=float,
        default=PHRASE_GAP,
        help=f"Pause (seconds) that starts a new phrase (default: {PHRASE_GAP})",
    )
    p.add_argument(
        "--max-words",
        type=int,
        default=MAX_WORDS_PER_PHRASE,
        help=f"Max words per phrase (default: {MAX_WORDS_PER_PHRASE})",
    )
    p.add_argument("--no-censor", action="store_true", help="Leave swear words uncensored in the ASS text")
    p.add_argument(
        "--dump-words",
        type=Path,
        help="Write the (post-offset, pre-censor) word timings as JSON",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run the profanity-censor unit checks and exit",
    )
    return p.parse_args(argv)


def _self_test() -> int:
    cases = {
        "fuck": "***",
        "FUCKING": "***",
        "fucked": "***",
        "fucking,": "***,",
        "shit": "***",
        "bitch": "***",
        "ass": "***",
        "asshole": "***",
        "damn": "***",
        "dick": "***",
        "pussy": "***",
        "cunt": "***",
        "motherfucker": "***",
        "bullshit": "***",
        "nigger": "***",
        "nigga": "***",
        "fuck-ass": "***-***",
        "Fuck-Ass!": "***-***!",
        "class": "class",
        "pass": "pass",
        "glass": "glass",
        "assistant": "assistant",
        "assessment": "assessment",
        "hello": "hello",
        '"fuck"': '"***"',
        "what": "what",
        "pissed": "***",
    }
    failed = 0
    for src, expect in cases.items():
        got = censor_word(src)
        if got != expect:
            print(f"FAIL {src!r} -> {got!r} (expected {expect!r})", file=sys.stderr)
            failed += 1
    if failed:
        print(f"{failed} censor tests failed", file=sys.stderr)
        return 1
    print(f"censor self-test ok ({len(cases)} cases)")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return _self_test()

    if args.words is None and args.audio is None:
        print("error: provide an audio/video file, or --words JSON", file=sys.stderr)
        return 2

    out = args.output
    if out is None:
        base = args.audio if args.audio is not None else args.words
        out = base.with_suffix(".ass")

    title = args.title or out.stem
    clip_dur = args.duration

    if args.words is not None:
        words = window_words(load_words_json(args.words), args.start, args.duration)
        if clip_dur is None and words:
            clip_dur = max(float(w["end"]) for w in words)
    else:
        pcm, clip_dur = load_audio_pcm(args.audio, args.start, args.duration)
        lang = None if (args.language or "auto").lower() in {"auto", "none", ""} else args.language
        print(
            f"transcribing {args.audio} duration={clip_dur:.3f}s "
            f"model={args.model} lang={lang or 'auto'} vad={args.vad}",
            file=sys.stderr,
        )
        words = transcribe_pcm(
            pcm,
            args.model,
            lang,
            args.beam_size,
            vad_filter=args.vad,
            condition_on_previous_text=args.condition_prev,
            chunk_sec=args.chunk,
        )
        if len(words) < max(3, clip_dur / 8.0):
            print(
                f"warning: only {len(words)} words from {clip_dur:.1f}s of audio; "
                "consider --chunk 15 or passing --words plus a measured --offset",
                file=sys.stderr,
            )

    words = apply_offset(words, args.offset, clip_dur)

    if args.dump_words:
        args.dump_words.parent.mkdir(parents=True, exist_ok=True)
        args.dump_words.write_text(json.dumps(words, indent=2), encoding="utf-8")
        print(f"wrote {args.dump_words} words={len(words)}", file=sys.stderr)

    censored = maybe_censor_words(words, enabled=not args.no_censor)
    n_censored = sum(1 for a, b in zip(words, censored) if a["word"] != b["word"])
    phrases = group_phrases(censored, gap=args.gap, max_words=args.max_words)
    n_events = write_ass(out, title, phrases, clip_dur)
    print(
        f"wrote {out} events={n_events} phrases={len(phrases)} words={len(words)} censored={n_censored}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
