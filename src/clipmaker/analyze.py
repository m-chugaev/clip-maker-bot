from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

from clipmaker.config import Settings
from clipmaker.chat import download_chat
from clipmaker.download import download_audio
from clipmaker.errors import ClipError
from clipmaker.ffmpeg_util import extract_pcm
from clipmaker.loudness import measure_loudness
from clipmaker.moments import Candidate, propose_candidates
from clipmaker.rank import rank_candidates
from clipmaker.subs import quote_from_words
from clipmaker.transcribe import pcm_from_s16le, transcribe_pcm

logger = logging.getLogger(__name__)


def analyze_vod(
    url: str,
    video_id: str,
    duration: float,
    settings: Settings,
    work: Path,
    ffmpeg: str,
) -> list[Candidate]:
    messages = []
    try:
        messages = download_chat(video_id, 0, max(1, int(duration)))
    except ClipError:
        logger.exception("chat download failed")
    times: list[float] = []
    levels: list[float] = []
    audio_path: Path | None = None
    try:
        audio_path = download_audio(url, work / "audio", ffmpeg=ffmpeg)
        times, levels = measure_loudness(ffmpeg, str(audio_path))
    except ClipError:
        logger.exception("loudness failed")
    if not messages and not levels:
        raise ClipError("не разобрал моменты")
    candidates = propose_candidates(
        messages,
        times,
        levels,
        duration,
        limit=settings.max_candidates,
    )
    if not candidates:
        return []
    enriched: list[Candidate] = []
    for candidate in candidates:
        quote = candidate.quote
        if audio_path is not None:
            try:
                raw, _seconds = extract_pcm(
                    ffmpeg,
                    audio_path,
                    candidate.start,
                    max(0.5, candidate.end - candidate.start),
                )
                spoken = quote_from_words(transcribe_pcm(pcm_from_s16le(raw), settings))
                if spoken:
                    quote = spoken
            except ClipError:
                logger.exception("candidate transcript failed")
        enriched.append(replace(candidate, quote=quote))
    return rank_candidates(enriched, settings)
