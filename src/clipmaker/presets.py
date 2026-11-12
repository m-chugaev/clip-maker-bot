from __future__ import annotations

import json
from pathlib import Path

from clipmaker.graph import Crop


def normalize_login(login: str) -> str:
    return (login or "").strip().lstrip("@").lower()


class PresetStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._items: dict[str, Crop] = {}
        self.load()

    def load(self) -> None:
        if not self.path.is_file():
            self._items = {}
            return
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        items: dict[str, Crop] = {}
        if isinstance(raw, dict):
            for key, value in raw.items():
                if not isinstance(value, dict):
                    continue
                items[normalize_login(str(key))] = Crop(
                    x=int(value.get("x", 0)),
                    y=int(value.get("y", 0)),
                    w=int(value.get("w", 0)),
                    h=int(value.get("h", 0)),
                    ref_width=int(value.get("ref_width", 1920)),
                    ref_height=int(value.get("ref_height", 1080)),
                    no_webcam=bool(value.get("no_webcam", False)),
                )
        self._items = items

    def get(self, channel: str) -> Crop | None:
        return self._items.get(normalize_login(channel))

    def set(self, channel: str, crop: Crop) -> None:
        self._items[normalize_login(channel)] = crop
        self._write()

    def items(self) -> list[tuple[str, Crop]]:
        return sorted(self._items.items(), key=lambda item: item[0])

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            login: {
                "x": crop.x,
                "y": crop.y,
                "w": crop.w,
                "h": crop.h,
                "ref_width": crop.ref_width,
                "ref_height": crop.ref_height,
                "no_webcam": crop.no_webcam,
            }
            for login, crop in self.items()
        }
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.path)


class UserPrefs:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._overlay: dict[str, bool] = {}
        self._hookcheck: dict[str, bool] = {}
        self._qaframes: dict[str, bool] = {}
        self.load()

    def load(self) -> None:
        if not self.path.is_file():
            self._overlay = {}
            self._hookcheck = {}
            self._qaframes = {}
            return
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        overlay = raw.get("overlay") if isinstance(raw, dict) else None
        hookcheck = raw.get("hookcheck") if isinstance(raw, dict) else None
        qaframes = raw.get("qaframes") if isinstance(raw, dict) else None
        self._overlay = {str(key): bool(value) for key, value in (overlay or {}).items()}
        self._hookcheck = (
            {str(key): bool(value) for key, value in hookcheck.items()} if isinstance(hookcheck, dict) else {}
        )
        self._qaframes = (
            {str(key): bool(value) for key, value in qaframes.items()} if isinstance(qaframes, dict) else {}
        )

    def overlay(self, user_id: int) -> bool | None:
        key = str(user_id)
        if key not in self._overlay:
            return None
        return self._overlay[key]

    def set_overlay(self, user_id: int, enabled: bool) -> None:
        self._overlay[str(user_id)] = enabled
        self._write()

    def hookcheck(self, user_id: int) -> bool | None:
        key = str(user_id)
        if key not in self._hookcheck:
            return None
        return self._hookcheck[key]

    def set_hookcheck(self, user_id: int, enabled: bool) -> None:
        self._hookcheck[str(user_id)] = enabled
        self._write()

    def qaframes(self, user_id: int) -> bool | None:
        key = str(user_id)
        if key not in self._qaframes:
            return None
        return self._qaframes[key]

    def set_qaframes(self, user_id: int, enabled: bool) -> None:
        self._qaframes[str(user_id)] = enabled
        self._write()

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "overlay": self._overlay,
            "hookcheck": self._hookcheck,
            "qaframes": self._qaframes,
        }
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.path)


def resolve_overlay(message_flag: bool | None, user_pref: bool | None, default: bool) -> bool:
    if message_flag is not None:
        return message_flag
    if user_pref is not None:
        return user_pref
    return default


def resolve_hookcheck(user_pref: bool | None) -> bool:
    return bool(user_pref)


def resolve_qaframes(user_pref: bool | None) -> bool:
    return bool(user_pref)
