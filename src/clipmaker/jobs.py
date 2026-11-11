from __future__ import annotations

import json
import secrets
import time
from dataclasses import dataclass
from pathlib import Path

from clipmaker.graph import Crop
from clipmaker.pipeline import ClipSpec

JOB_TTL_SECONDS = 7 * 24 * 3600
RESTART_PREFIX = "re:"


@dataclass(frozen=True)
class SavedJob:
    id: str
    user_id: int
    chat_id: int
    kind: str
    created: float
    payload: dict


class JobStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._items: dict[str, SavedJob] = {}
        self._load()
        self.prune()

    def save(
        self,
        user_id: int,
        chat_id: int,
        kind: str,
        payload: dict,
        *,
        created: float | None = None,
    ) -> str:
        job_id = self._new_id()
        self._items[job_id] = SavedJob(
            job_id,
            user_id,
            chat_id,
            kind,
            time.time() if created is None else created,
            payload,
        )
        self._save()
        return job_id

    def get(self, job_id: str) -> SavedJob | None:
        return self._items.get(job_id)

    def prune(self, now: float | None = None) -> None:
        moment = time.time() if now is None else now
        cutoff = moment - JOB_TTL_SECONDS
        stale = [key for key, job in self._items.items() if job.created < cutoff]
        if not stale:
            return
        for key in stale:
            self._items.pop(key, None)
        self._save()

    def _new_id(self) -> str:
        for _ in range(8):
            job_id = secrets.token_hex(4)
            if job_id not in self._items:
                return job_id
        return secrets.token_hex(8)

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeError):
            return
        if not isinstance(data, dict):
            return
        for key, row in data.items():
            if not isinstance(row, dict) or not isinstance(row.get("payload"), dict):
                continue
            try:
                self._items[str(key)] = SavedJob(
                    str(key),
                    int(row.get("user_id") or 0),
                    int(row.get("chat_id") or 0),
                    str(row.get("kind") or ""),
                    float(row.get("created") or 0),
                    row["payload"],
                )
            except (TypeError, ValueError):
                continue

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            job.id: {
                "user_id": job.user_id,
                "chat_id": job.chat_id,
                "kind": job.kind,
                "created": job.created,
                "payload": job.payload,
            }
            for job in self._items.values()
        }
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temporary.replace(self.path)


def restart_callback(job_id: str) -> str:
    return f"{RESTART_PREFIX}{job_id}"


def parse_restart(data: str) -> str | None:
    if not data.startswith(RESTART_PREFIX):
        return None
    job_id = data[len(RESTART_PREFIX) :]
    if not job_id or len(data.encode()) > 64:
        return None
    return job_id


def clip_payload(spec: ClipSpec) -> dict:
    crop = None
    if spec.crop is not None:
        crop = {
            "x": spec.crop.x,
            "y": spec.crop.y,
            "w": spec.crop.w,
            "h": spec.crop.h,
            "ref_width": spec.crop.ref_width,
            "ref_height": spec.crop.ref_height,
            "no_webcam": spec.crop.no_webcam,
        }
    return {
        "url": spec.url,
        "vod_id": spec.vod_id,
        "channel": spec.channel,
        "start": spec.start,
        "end": spec.end,
        "overlay": spec.overlay,
        "no_webcam": spec.no_webcam,
        "vod_duration": spec.vod_duration,
        "crop": crop,
    }


def clip_from_payload(payload: dict) -> ClipSpec:
    raw = payload.get("crop")
    crop = None
    if isinstance(raw, dict):
        crop = Crop(
            int(raw.get("x") or 0),
            int(raw.get("y") or 0),
            int(raw.get("w") or 0),
            int(raw.get("h") or 0),
            int(raw.get("ref_width") or 1920),
            int(raw.get("ref_height") or 1080),
            bool(raw.get("no_webcam") or False),
        )
    return ClipSpec(
        url=str(payload.get("url") or ""),
        vod_id=str(payload.get("vod_id") or ""),
        channel=str(payload.get("channel") or ""),
        start=float(payload.get("start") or 0),
        end=float(payload.get("end") or 0),
        overlay=bool(payload.get("overlay") or False),
        no_webcam=bool(payload.get("no_webcam") or False),
        crop=crop,
        vod_duration=float(payload.get("vod_duration") or 0),
    )
