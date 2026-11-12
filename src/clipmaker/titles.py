from __future__ import annotations

import json
import logging
from collections.abc import Callable

import httpx

from clipmaker.config import Settings
from clipmaker.edit import (
    best_title,
    first_spoken_line,
    hook_title,
    parse_title_response,
)
from clipmaker.subs import Word

logger = logging.getLogger(__name__)

SYSTEM = (
    "You write one-line YouTube Shorts hook titles for Twitch clips. "
    "English. 3 to 5 words. Uppercase. One line. Concrete to what happens. "
    "Write a new phrase. Do not copy or lightly edit a spoken line. "
    "Do not repeat the first spoken line. Never end mid-sentence or on a dangling word "
    "such as a, the, of, to, at, this, I, my, or with. "
    "No greetings or filler. "
    "Use a scroll-stopping formula: intrigue or understatement, a challenge or extreme, "
    "a mistake or pain, a comparison, or a concrete number when the clip has one. "
    "Aim for emotion, conflict, or an unusual situation. "
    "Style reference: HE WALKED INTO THE FIRE. "
    "If rejected titles are listed, write different ones. "
    'Reply with JSON only: {"titles": ["...", "...", "...", "...", "..."]}.'
)


def _transcript(words: list[Word], limit: int = 120) -> str:
    text = " ".join(word.word.strip() for word in words if word.word.strip())
    parts = text.split()
    if len(parts) > limit:
        text = " ".join(parts[:limit])
    return text.replace("<", "").replace(">", "")


def title_prompt(words: list[Word], *, channel: str, game: str, rejected: list[str]) -> str:
    payload = {
        "channel": channel,
        "game": game,
        "first_spoken_line": first_spoken_line(words),
        "transcript": _transcript(words),
        "rejected": rejected,
        "count": 5,
    }
    return json.dumps(payload, ensure_ascii=False)


def choose_hook_title(
    words: list[Word],
    complete: Callable[[str], str],
    *,
    channel: str = "",
    game: str = "",
) -> str:
    rejected: list[str] = []
    for _attempt in range(2):
        try:
            content = complete(title_prompt(words, channel=channel, game=game, rejected=rejected))
        except Exception:
            logger.warning("hook title llm failed")
            break
        candidates = parse_title_response(content)
        chosen = best_title(candidates, words)
        if chosen:
            return chosen
        rejected = candidates
    logger.warning("hook title used trimmed fallback")
    return hook_title(words)


def _request_titles(settings: Settings, prompt: str) -> str:
    url = settings.openai_base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": settings.openai_model,
        "temperature": 0.8,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
    }
    response = httpx.post(
        url,
        headers={"Authorization": f"Bearer {settings.openai_api_key}"},
        json=payload,
        timeout=30.0,
    )
    response.raise_for_status()
    data = response.json()
    return str(data["choices"][0]["message"]["content"])


def llm_hook_title(
    words: list[Word],
    settings: Settings,
    *,
    channel: str = "",
    game: str = "",
) -> str:
    if not (settings.openai_api_key or "").strip():
        logger.warning("hook title llm skipped, no api key")
        return hook_title(words)
    return choose_hook_title(
        words,
        lambda prompt: _request_titles(settings, prompt),
        channel=channel,
        game=game,
    )
