#!/usr/bin/env bash
# Wrapper around add_end_overlay.py — same arguments.
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
exec python3 "$DIR/add_end_overlay.py" "$@"
