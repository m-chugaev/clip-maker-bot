from __future__ import annotations

import json
import logging
import re
from dataclasses import replace

import httpx

from clipmaker.config import Settings
from clipmaker.moments import Candidate
from clipmaker.timeparse import format_hms

logger = logging.getLogger(__name__)

SYSTEM = (
    "You rank candidate Twitch clip windows. "
    "Reply with JSON only: {\"picks\":[{\"id\":\"0\",\"quote\":\"short quote\"}]}. "
    "Use only the given ids. quote is 3-8 words copied from that candidate's transcript. "
    "Do not invent timestamps."
)


def parse_rank_response(content: str) -> list[dict]:
    text = (content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text).strip()
    data = json.loads(text)
    picks = data.get("picks") if isinstance(data, dict) else data
    if not isinstance(picks, list):
        raise ValueError("picks")
    return [item for item in picks if isinstance(item, dict)]


def apply_ranking(candidates: list[Candidate], picks: list[dict]) -> list[Candidate]:
    by_id = {str(index): candidate for index, candidate in enumerate(candidates)}
    ordered: list[Candidate] = []
    used: set[str] = set()
    for pick in picks:
        ident = str(pick.get("id", "")).strip()
        if ident not in by_id or ident in used:
            continue
        candidate = by_id[ident]
        quote = str(pick.get("quote") or "").strip()
        if quote:
            candidate = replace(candidate, quote=quote[:80])
        ordered.append(candidate)
        used.add(ident)
    for index, candidate in enumerate(candidates):
        if str(index) not in used:
            ordered.append(candidate)
    return ordered


def _user_payload(candidates: list[Candidate]) -> list[dict]:
    payload = []
    for index, candidate in enumerate(candidates):
        payload.append(
            {
                "id": str(index),
                "start": format_hms(candidate.start),
                "end": format_hms(candidate.end),
                "score": round(candidate.score, 2),
                "chat_per_sec": round(candidate.chat_per_sec, 2),
                "baseline_per_sec": round(candidate.baseline_per_sec, 2),
                "laugh_share": round(candidate.laugh_share, 3),
                "quote": candidate.quote,
            }
        )
    return payload


def rank_candidates(candidates: list[Candidate], settings: Settings) -> list[Candidate]:
    if not candidates or not settings.openai_api_key:
        return candidates
    body = {
        "model": settings.openai_model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(_user_payload(candidates), ensure_ascii=False)},
        ],
    }
    url = settings.openai_base_url.rstrip("/") + "/chat/completions"
    try:
        response = httpx.post(
            url,
            headers={"Authorization": f"Bearer {settings.openai_api_key}"},
            json=body,
            timeout=90,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        return apply_ranking(candidates, parse_rank_response(content))
    except Exception:
        logger.exception("llm rank failed")
        return candidates
