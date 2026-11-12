from pathlib import Path

import pytest

from clipmaker.config import (
    load_settings,
    parse_allowed_user_ids,
    parse_bool,
    parse_env_file,
)
from clipmaker.errors import ConfigError
from clipmaker.graph import Crop
from clipmaker.presets import (
    PresetStore,
    UserPrefs,
    resolve_hookcheck,
    resolve_overlay,
    resolve_qaframes,
)


def test_allowed_ids_int_csv_and_json():
    assert parse_allowed_user_ids("123") == frozenset({123})
    assert parse_allowed_user_ids("123, 456") == frozenset({123, 456})
    assert parse_allowed_user_ids("[123, 456]") == frozenset({123, 456})
    assert parse_allowed_user_ids('["9", 10]') == frozenset({9, 10})
    assert parse_allowed_user_ids("") == frozenset()
    assert parse_allowed_user_ids("123,") == frozenset({123})


def test_allowed_ids_reject_garbage():
    with pytest.raises(ConfigError):
        parse_allowed_user_ids("abc")
    with pytest.raises(ConfigError):
        parse_allowed_user_ids("0")
    with pytest.raises(ConfigError):
        parse_allowed_user_ids('{"a": 1}')


def test_bool_and_env_file():
    assert parse_bool("да", False) is True
    assert parse_bool("off", True) is False
    assert parse_bool("", True) is True
    parsed = parse_env_file('# c\nexport BOT_TOKEN="abc"\nALLOWED_USER_IDS=1, 2\n\nSUBSCRIBE_OVERLAY=0\n')
    assert parsed["BOT_TOKEN"] == "abc"
    assert parsed["ALLOWED_USER_IDS"] == "1, 2"
    assert parsed["SUBSCRIBE_OVERLAY"] == "0"


def test_load_settings_file_and_override(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "BOT_TOKEN=from-file\nALLOWED_USER_IDS=5\nSUBSCRIBE_OVERLAY=1\nVIDEO_PRESET=slow\nVIDEO_CRF=18\n",
        encoding="utf-8",
    )
    settings = load_settings({"BOT_TOKEN": "from-env", "ENV_FILE": str(env_file)}, root=tmp_path)
    assert settings.bot_token == "from-env"
    assert settings.allowed_user_ids == frozenset({5})
    assert settings.overlay_default is True
    assert settings.video_crf == 18
    assert settings.video_preset == "slow"
    assert settings.openai_base_url == "https://polza.ai/api/v1"
    assert settings.openai_model == "openai/gpt-4o-mini"
    assert settings.whisper_language == "en"
    assert settings.telegram_max_bytes == 48 * 1024 * 1024


def test_local_api_raises_upload_limit(tmp_path: Path):
    settings = load_settings(
        {"BOT_TOKEN": "t", "LOCAL_BOT_API_URL": "http://127.0.0.1:8081/"},
        root=tmp_path,
    )
    assert settings.uses_local_api
    assert settings.local_bot_api_url == "http://127.0.0.1:8081"
    assert settings.telegram_max_bytes == 1900 * 1024 * 1024


def test_explicit_byte_limit_wins(tmp_path: Path):
    settings = load_settings(
        {
            "BOT_TOKEN": "t",
            "LOCAL_BOT_API_URL": "http://127.0.0.1:8081",
            "TELEGRAM_MAX_BYTES": "10000000",
        },
        root=tmp_path,
    )
    assert settings.telegram_max_bytes == 10_000_000


def test_youtube_privacy_default_and_path(tmp_path: Path):
    settings = load_settings({"BOT_TOKEN": "t"}, root=tmp_path)
    assert settings.youtube_privacy == "private"
    assert settings.youtube_client_secrets == tmp_path / "data" / "youtube_client_secret.json"
    assert settings.youtube_token_path == tmp_path / "data" / "youtube_token.json"
    custom = load_settings(
        {"BOT_TOKEN": "t", "YOUTUBE_CLIENT_SECRETS": "secrets/client.json", "YOUTUBE_PRIVACY": "unlisted"},
        root=tmp_path,
    )
    assert custom.youtube_privacy == "unlisted"
    assert custom.youtube_client_secrets == Path("secrets/client.json")
    with pytest.raises(ConfigError):
        load_settings({"BOT_TOKEN": "t", "YOUTUBE_PRIVACY": "friends"}, root=tmp_path)


def test_missing_token(tmp_path: Path):
    with pytest.raises(ConfigError):
        load_settings({"BOT_TOKEN": ""}, root=tmp_path)


def test_bad_preset(tmp_path: Path):
    with pytest.raises(ConfigError):
        load_settings({"BOT_TOKEN": "t", "VIDEO_PRESET": "potato"}, root=tmp_path)


def test_presets_and_overlay_preference(tmp_path: Path):
    store = PresetStore(tmp_path / "presets.json")
    store.set("RealKatieB", Crop(0, 314, 397, 223))
    again = PresetStore(tmp_path / "presets.json")
    saved = again.get("realkatieb")
    assert saved is not None
    assert (saved.x, saved.y, saved.w, saved.h) == (0, 314, 397, 223)
    prefs = UserPrefs(tmp_path / "prefs.json")
    assert prefs.overlay(7) is None
    prefs.set_overlay(7, True)
    assert UserPrefs(tmp_path / "prefs.json").overlay(7) is True
    assert resolve_overlay(None, True, False) is True
    assert resolve_overlay(False, True, True) is False
    assert resolve_overlay(None, None, False) is False


def test_hookcheck_is_off_until_toggled(tmp_path: Path):
    path = tmp_path / "prefs.json"
    path.write_text('{"overlay": {"3": true}}\n', encoding="utf-8")
    prefs = UserPrefs(path)
    assert prefs.overlay(3) is True
    assert prefs.hookcheck(3) is None
    assert resolve_hookcheck(None) is False
    assert resolve_hookcheck(False) is False
    assert resolve_hookcheck(True) is True
    prefs.set_hookcheck(3, True)
    prefs.set_overlay(9, False)
    again = UserPrefs(path)
    assert again.hookcheck(3) is True
    assert again.overlay(3) is True
    assert again.overlay(9) is False
    again.set_hookcheck(3, False)
    stored = UserPrefs(path)
    assert stored.hookcheck(3) is False
    assert resolve_hookcheck(stored.hookcheck(3)) is False
    assert stored.overlay(9) is False


def test_qaframes_is_off_until_toggled(tmp_path: Path):
    path = tmp_path / "prefs.json"
    path.write_text('{"overlay": {"3": true}, "hookcheck": {"3": true}}\n', encoding="utf-8")
    prefs = UserPrefs(path)
    assert prefs.qaframes(3) is None
    assert resolve_qaframes(None) is False
    assert resolve_qaframes(False) is False
    assert resolve_qaframes(True) is True
    prefs.set_qaframes(3, True)
    again = UserPrefs(path)
    assert again.qaframes(3) is True
    assert again.overlay(3) is True
    assert again.hookcheck(3) is True
    again.set_overlay(3, False)
    stored = UserPrefs(path)
    assert stored.qaframes(3) is True
    assert stored.hookcheck(3) is True
    assert stored.overlay(3) is False
    stored.set_qaframes(3, False)
    assert resolve_qaframes(UserPrefs(path).qaframes(3)) is False
