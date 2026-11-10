#!/bin/bash
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/lib.sh"
if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "этот скрипт для macOS" >&2
  exit 1
fi
ROOT="$(clipmaker_root)"
clipmaker_need_uv
clipmaker_venv "$ROOT"
clipmaker_font "$ROOT"
clipmaker_face_model "$ROOT"
clipmaker_ffmpeg "$ROOT"
clipmaker_link_ffmpeg "$ROOT"
if [[ ! -f "$ROOT/.env" ]]; then
  echo "создай $ROOT/.env из .env.example и запусти скрипт ещё раз" >&2
  exit 1
fi
clipmaker_plist "$ROOT"
clipmaker_reload
echo "запущен com.mikhailchugaev.clip-maker-bot"
echo "логи: $HOME/Library/Logs/ClipMakerBot/"
