from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from clipmaker.errors import ConfigError

ENV_FILE_NAME = ".env"
X264_PRESETS = {
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
}
DEFAULT_TELEGRAM_BYTES = 48 * 1024 * 1024
LOCAL_API_BYTES = 1900 * 1024 * 1024
YOUTUBE_PRIVACY = {"private", "unlisted", "public"}


def parse_env_file(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def parse_allowed_user_ids(raw: str) -> frozenset[int]:
    text = (raw or "").strip()
    if not text:
        return frozenset()
    try:
        if text.startswith("["):
            data = json.loads(text)
            if not isinstance(data, list):
                raise ConfigError("ALLOWED_USER_IDS")
            parts = data
        else:
            parts = [part.strip() for part in text.split(",") if part.strip()]
        ids = frozenset(_as_user_id(part) for part in parts)
    except ConfigError:
        raise
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ConfigError("ALLOWED_USER_IDS") from exc
    return ids


def _as_user_id(value: object) -> int:
    if isinstance(value, bool) or value is None:
        raise ConfigError("ALLOWED_USER_IDS")
    if isinstance(value, int):
        number = value
    else:
        token = str(value).strip()
        if not token or not token.lstrip("-").isdigit():
            raise ConfigError("ALLOWED_USER_IDS")
        number = int(token)
    if number <= 0:
        raise ConfigError("ALLOWED_USER_IDS")
    return number


def parse_bool(value: str | None, default: bool) -> bool:
    if value is None or value.strip() == "":
        return default
    token = value.strip().lower()
    if token in {"1", "true", "yes", "on", "да"}:
        return True
    if token in {"0", "false", "no", "off", "нет"}:
        return False
    raise ConfigError(f"bool: {token}")


def _optional(data: Mapping[str, str], key: str) -> str | None:
    if key not in data:
        return None
    return data[key]


def _int_value(data: Mapping[str, str], key: str, default: int, low: int, high: int) -> int:
    raw = _optional(data, key)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ConfigError(key) from exc
    if value < low or value > high:
        raise ConfigError(key)
    return value


def _float_value(data: Mapping[str, str], key: str, default: float, low: float, high: float) -> float:
    raw = _optional(data, key)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ConfigError(key) from exc
    if value < low or value > high:
        raise ConfigError(key)
    return value


@dataclass(frozen=True)
class Settings:
    bot_token: str
    allowed_user_ids: frozenset[int]
    root: Path
    whisper_model: str
    whisper_language: str
    whisper_device: str
    whisper_compute_type: str
    openai_base_url: str
    openai_api_key: str
    openai_model: str
    local_bot_api_url: str
    ffmpeg_path: str
    data_dir: Path
    temp_dir: Path
    font_path: Path
    presets_path: Path
    prefs_path: Path
    overlay_path: Path
    whisper_cache: Path
    overlay_default: bool
    overlay_margin: int
    max_clip_seconds: float
    section_pad_seconds: float
    section_tail_seconds: float
    telegram_max_bytes: int
    video_crf: int
    video_preset: str
    max_candidates: int
    analyze_max_seconds: float
    youtube_client_secrets: Path
    youtube_token_path: Path
    youtube_privacy: str
    youtube_clips_dir: Path
    youtube_index_path: Path
    jobs_path: Path

    @property
    def uses_local_api(self) -> bool:
        return bool(self.local_bot_api_url)


def load_settings(
    environ: Mapping[str, str] | None = None,
    root: Path | None = None,
) -> Settings:
    process_env = dict(os.environ if environ is None else environ)
    if root is None:
        configured = process_env.get("CLIPMAKER_ROOT") or ""
        root = Path(configured) if configured else Path.cwd()
    root = root.resolve()
    env_file = Path(process_env["ENV_FILE"]) if process_env.get("ENV_FILE") else root / ENV_FILE_NAME
    file_env: dict[str, str] = {}
    if env_file.is_file():
        file_env = parse_env_file(env_file.read_text(encoding="utf-8"))
    data = {**file_env, **process_env}
    token = (data.get("BOT_TOKEN") or "").strip()
    if not token:
        raise ConfigError("нет BOT_TOKEN")
    ids = parse_allowed_user_ids(data.get("ALLOWED_USER_IDS") or "")
    data_dir = Path(data["DATA_DIR"]).expanduser() if (data.get("DATA_DIR") or "").strip() else root / "data"
    temp_dir = Path(data["TEMP_DIR"]).expanduser() if (data.get("TEMP_DIR") or "").strip() else data_dir / "tmp"
    font_path = root / "assets" / "fonts" / "Anton-Regular.ttf"
    if (data.get("FONT_PATH") or "").strip():
        font_path = Path(data["FONT_PATH"]).expanduser()
    overlay_path = root / "assets" / "subscribe_default.mp4"
    if (data.get("OVERLAY_PATH") or "").strip():
        overlay_path = Path(data["OVERLAY_PATH"]).expanduser()
    local_api = (data.get("LOCAL_BOT_API_URL") or "").strip().rstrip("/")
    if "TELEGRAM_MAX_BYTES" in data and (data.get("TELEGRAM_MAX_BYTES") or "").strip():
        telegram_max = _int_value(data, "TELEGRAM_MAX_BYTES", DEFAULT_TELEGRAM_BYTES, 1_000_000, 2_000_000_000)
    elif local_api:
        telegram_max = LOCAL_API_BYTES
    else:
        telegram_max = DEFAULT_TELEGRAM_BYTES
    preset = (data.get("VIDEO_PRESET") or "slow").strip().lower() or "slow"
    if preset not in X264_PRESETS:
        raise ConfigError("VIDEO_PRESET")
    privacy = (data.get("YOUTUBE_PRIVACY") or "private").strip().lower() or "private"
    if privacy not in YOUTUBE_PRIVACY:
        raise ConfigError("YOUTUBE_PRIVACY")
    secrets = data_dir / "youtube_client_secret.json"
    if (data.get("YOUTUBE_CLIENT_SECRETS") or "").strip():
        secrets = Path(data["YOUTUBE_CLIENT_SECRETS"]).expanduser()
    language = (data.get("WHISPER_LANGUAGE") or "en").strip() or "en"
    return Settings(
        bot_token=token,
        allowed_user_ids=ids,
        root=root,
        whisper_model=(data.get("WHISPER_MODEL") or "small").strip() or "small",
        whisper_language=language,
        whisper_device=(data.get("WHISPER_DEVICE") or "cpu").strip() or "cpu",
        whisper_compute_type=(data.get("WHISPER_COMPUTE_TYPE") or "int8").strip() or "int8",
        openai_base_url=(data.get("OPENAI_BASE_URL") or "https://polza.ai/api/v1").strip().rstrip("/"),
        openai_api_key=(data.get("OPENAI_API_KEY") or "").strip(),
        openai_model=(data.get("OPENAI_MODEL") or "openai/gpt-4o-mini").strip() or "openai/gpt-4o-mini",
        local_bot_api_url=local_api,
        ffmpeg_path=(data.get("FFMPEG_PATH") or "").strip(),
        data_dir=data_dir,
        temp_dir=temp_dir,
        font_path=font_path,
        presets_path=data_dir / "presets.json",
        prefs_path=data_dir / "prefs.json",
        overlay_path=overlay_path,
        whisper_cache=data_dir / "whisper",
        overlay_default=parse_bool(data.get("SUBSCRIBE_OVERLAY"), False),
        overlay_margin=_int_value(data, "OVERLAY_MARGIN", 260, 0, 900),
        max_clip_seconds=_float_value(data, "MAX_CLIP_SECONDS", 180, 1, 900),
        section_pad_seconds=_float_value(data, "SECTION_PAD_SECONDS", 2, 0, 30),
        section_tail_seconds=_float_value(data, "SECTION_TAIL_SECONDS", 0.25, 0, 5),
        telegram_max_bytes=telegram_max,
        video_crf=_int_value(data, "VIDEO_CRF", 18, 0, 51),
        video_preset=preset,
        max_candidates=_int_value(data, "MAX_CANDIDATES", 6, 1, 12),
        analyze_max_seconds=_float_value(data, "ANALYZE_MAX_SECONDS", 10 * 3600, 60, 24 * 3600),
        youtube_client_secrets=secrets,
        youtube_token_path=data_dir / "youtube_token.json",
        youtube_privacy=privacy,
        youtube_clips_dir=data_dir / "clips",
        youtube_index_path=data_dir / "youtube_clips.json",
        jobs_path=data_dir / "jobs.json",
    )


def project_root() -> Path:
    configured = os.environ.get("CLIPMAKER_ROOT")
    if configured:
        return Path(configured)
    return Path.cwd()
