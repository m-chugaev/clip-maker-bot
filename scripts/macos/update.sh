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
clipmaker_venv "$ROOT"
clipmaker_font "$ROOT"
clipmaker_face_model "$ROOT"
clipmaker_ffmpeg "$ROOT"
clipmaker_link_ffmpeg "$ROOT"
clipmaker_plist "$ROOT"
clipmaker_reload
echo "обновлён com.mikhailchugaev.clip-maker-bot"
