#!/bin/bash
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/lib.sh"
if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "этот скрипт для macOS" >&2
  exit 1
fi
ROOT="$(clipmaker_root)"
cd "$ROOT"
git pull --ff-only
clipmaker_need_uv
if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  clipmaker_venv "$ROOT"
else
  uv pip install --python "$ROOT/.venv/bin/python" -e "$ROOT"
fi
clipmaker_font "$ROOT"
clipmaker_ffmpeg "$ROOT"
clipmaker_plist "$ROOT"
clipmaker_reload
echo "обновлён com.mikhailchugaev.clip-maker-bot"
