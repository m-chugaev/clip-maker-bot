#!/bin/bash
set -euo pipefail

clipmaker_root() {
  cd "$(dirname "${BASH_SOURCE[0]}")/../.."
  pwd
}

clipmaker_need_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    echo "поставь uv: https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
  fi
}

clipmaker_venv() {
  local root="$1"
  cd "$root"
  uv venv --python 3.12 --managed-python --allow-existing
  uv pip install --python "$root/.venv/bin/python" -e "$root"
}

clipmaker_font() {
  local root="$1"
  local font="$root/assets/fonts/Anton-Regular.ttf"
  mkdir -p "$root/assets/fonts"
  if [[ -s "$font" ]]; then
    return 0
  fi
  curl -fsSL -o "$font" "https://github.com/google/fonts/raw/main/ofl/anton/Anton-Regular.ttf"
}

clipmaker_face_model() {
  local root="$1"
  local dest="$root/assets/models/face_detection_yunet_2023mar.onnx"
  mkdir -p "$root/assets/models"
  if [[ -s "$dest" ]]; then
    return 0
  fi
  if ! curl -fsSL -o "$dest" "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"; then
    rm -f "$dest"
    echo "модель лица не скачалась, останется Haar" >&2
  fi
}

clipmaker_ffmpeg_ok() {
  local bin="$1"
  local filters encoders
  [[ -x "$bin" ]] || return 1
  filters="$("$bin" -hide_banner -filters 2>/dev/null)" || return 1
  encoders="$("$bin" -hide_banner -encoders 2>/dev/null)" || return 1
  grep -w -q chromakey <<<"$filters" || return 1
  grep -w -q despill <<<"$filters" || return 1
  grep -w -q ass <<<"$filters" || return 1
  grep -w -q libx264 <<<"$encoders" || return 1
}

clipmaker_ffmpeg() {
  local root="$1"
  local dest="$root/assets/bin/ffmpeg"
  mkdir -p "$root/assets/bin"
  if clipmaker_ffmpeg_ok "$dest"; then
    return 0
  fi
  local arch url sha
  arch="$(uname -m)"
  if [[ "$arch" == "arm64" ]]; then
    url="https://github.com/vanloctech/ffmpeg-macos/releases/download/ffmpeg-2026.06.11/ffmpeg-macos-arm64.tar.gz"
    sha="26f5133f88d5ab1254cc03499acef42dae2dbc574dd26e0dade8c968420127e9"
  else
    url="https://github.com/vanloctech/ffmpeg-macos/releases/download/ffmpeg-2026.06.11/ffmpeg-macos-x64.tar.gz"
    sha="8317f17790749fd3502384201fd4d9d2a998ff9b8452d3b8b54b3b9af6a16e39"
  fi
  local tmp found f
  tmp="$(mktemp -d)"
  curl -fsSL -o "$tmp/ffmpeg.tar.gz" "$url"
  echo "$sha  $tmp/ffmpeg.tar.gz" | shasum -a 256 -c -
  tar -xzf "$tmp/ffmpeg.tar.gz" -C "$tmp"
  found=""
  while IFS= read -r f; do
    if [[ -f "$f" && "$(basename "$f")" == "ffmpeg" ]]; then
      found="$f"
      break
    fi
  done < <(find "$tmp" -type f -name ffmpeg)
  if [[ -z "$found" ]]; then
    echo "в архиве нет ffmpeg" >&2
    rm -rf "$tmp"
    exit 1
  fi
  cp "$found" "$dest"
  chmod 755 "$dest"
  rm -rf "$tmp"
  if ! clipmaker_ffmpeg_ok "$dest"; then
    echo "скачанный ffmpeg без libx264/ass/chromakey/despill" >&2
    exit 1
  fi
}

clipmaker_link_ffmpeg() {
  local root="$1"
  local src="$root/assets/bin/ffmpeg"
  local dest="$root/.venv/bin/ffmpeg"
  local target
  if [[ ! -x "$src" ]]; then
    return 0
  fi
  mkdir -p "$root/.venv/bin"
  target="$(cd "$(dirname "$src")" && pwd)/$(basename "$src")"
  ln -sfn "$target" "$dest"
}

clipmaker_plist() {
  local root="$1"
  local python="$root/.venv/bin/python"
  local plist="$HOME/Library/LaunchAgents/com.mikhailchugaev.clip-maker-bot.plist"
  local logdir="$HOME/Library/Logs/ClipMakerBot"
  mkdir -p "$HOME/Library/LaunchAgents" "$logdir"
  ROOT_PATH="$root" PYTHON_PATH="$python" LOG_DIR="$logdir" PLIST_PATH="$plist" "$python" - <<'PY'
import os
from pathlib import Path
from xml.sax.saxutils import escape

root = os.environ["ROOT_PATH"]
python = os.environ["PYTHON_PATH"]
logdir = os.environ["LOG_DIR"]
path = Path(os.environ["PLIST_PATH"])
body = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.mikhailchugaev.clip-maker-bot</string>
  <key>ProgramArguments</key>
  <array>
    <string>{escape(python)}</string>
    <string>-u</string>
    <string>-m</string>
    <string>clipmaker</string>
  </array>
  <key>WorkingDirectory</key>
  <string>{escape(root)}</string>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>ThrottleInterval</key>
  <integer>10</integer>
  <key>StandardOutPath</key>
  <string>{escape(logdir)}/bot.log</string>
  <key>StandardErrorPath</key>
  <string>{escape(logdir)}/bot.err</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>CLIPMAKER_ROOT</key>
    <string>{escape(root)}</string>
    <key>PATH</key>
    <string>{escape(root)}/.venv/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
  </dict>
</dict>
</plist>
"""
path.write_text(body, encoding="utf-8")
PY
}

clipmaker_reload() {
  local domain="gui/$(id -u)"
  local label="com.mikhailchugaev.clip-maker-bot"
  local plist="$HOME/Library/LaunchAgents/${label}.plist"
  launchctl bootout "$domain" "$plist" >/dev/null 2>&1 || launchctl bootout "${domain}/${label}" >/dev/null 2>&1 || true
  local i
  for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40; do
    if ! launchctl print "${domain}/${label}" >/dev/null 2>&1; then
      break
    fi
    sleep 0.25
  done
  if launchctl print "${domain}/${label}" >/dev/null 2>&1; then
    echo "bootout не завершился" >&2
    exit 1
  fi
  launchctl enable "${domain}/${label}" >/dev/null 2>&1 || true
  local ok=0
  for i in 1 2 3 4 5; do
    if launchctl bootstrap "$domain" "$plist"; then
      ok=1
      break
    fi
    sleep 1
  done
  if [[ "$ok" -ne 1 ]]; then
    echo "bootstrap не удался" >&2
    exit 1
  fi
}
