from __future__ import annotations

import logging
import os
from functools import lru_cache

import numpy as np

from clipmaker.config import Settings
from clipmaker.errors import ClipError
from clipmaker.subs import Word

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _model(name: str, device: str, compute_type: str, cache: str):
    from faster_whisper import WhisperModel

    threads = max(1, (os.cpu_count() or 2) // 2)
    logger.info("whisper model=%s device=%s", name, device)
    return WhisperModel(
        name,
        device=device,
        compute_type=compute_type,
        download_root=cache or None,
        cpu_threads=threads,
    )


def transcribe_pcm(pcm: np.ndarray, settings: Settings, *, vad: bool = False) -> list[Word]:
    if pcm.size == 0:
        raise ClipError("нет звука")
    # Game hits, screams and laughter are not speech. The VAD filter was dropping
    # them before the editor could decide, so it stays off even if a caller asks.
    del vad
    model = _model(
        settings.whisper_model,
        settings.whisper_device,
        settings.whisper_compute_type,
        str(settings.whisper_cache),
    )
    language = settings.whisper_language.strip().lower()
    lang = None if language in {"", "auto", "none"} else language
    try:
        segments, _info = model.transcribe(
            np.ascontiguousarray(pcm, dtype=np.float32),
            language=lang,
            word_timestamps=True,
            vad_filter=False,
            beam_size=5,
        )
    except Exception as exc:
        raise ClipError("не получилось распознать речь") from exc
    words: list[Word] = []
    for segment in segments:
        for token in segment.words or []:
            text = (token.word or "").strip()
            if not text:
                continue
            words.append(Word(float(token.start), float(token.end), text))
    return words


def pcm_from_s16le(raw: bytes) -> np.ndarray:
    if not raw:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
