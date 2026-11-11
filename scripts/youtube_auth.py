from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clipmaker.config import load_settings
from clipmaker.errors import ClipError
from clipmaker.youtube import run_installed_auth


def main() -> int:
    settings = load_settings(root=ROOT)
    secrets = settings.youtube_client_secrets
    if not secrets.is_file():
        print(f"нет {secrets}")
        return 1
    try:
        run_installed_auth(secrets, settings.youtube_token_path)
    except ClipError as exc:
        print(str(exc))
        return 1
    print(f"токен сохранён: {settings.youtube_token_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
