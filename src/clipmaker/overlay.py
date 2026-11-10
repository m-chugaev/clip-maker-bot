from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from clipmaker.errors import ClipError
from clipmaker.ffmpeg_util import probe_media


@dataclass(frozen=True)
class ContentCrop:
    x: int
    y: int
    w: int
    h: int


def bbox_non_green(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    if frame.size == 0:
        return None
    red = frame[:, :, 0].astype(np.int16)
    green = frame[:, :, 1].astype(np.int16)
    blue = frame[:, :, 2].astype(np.int16)
    mask = (green > 90) & (green > (red * 1.35)) & (green > (blue * 1.35)) & ((green - np.maximum(red, blue)) > 40)
    content = ~mask
    if not bool(content.any()):
        return None
    ys, xs = np.where(content)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def pad_even_crop(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    width: int,
    height: int,
    pad: int = 12,
) -> ContentCrop:
    left = max(0, x0 - pad)
    top = max(0, y0 - pad)
    right = min(width - 1, x1 + pad)
    bottom = min(height - 1, y1 + pad)
    left -= left % 2
    top -= top % 2
    crop_w = right - left + 1
    crop_h = bottom - top + 1
    if crop_w % 2:
        crop_w = crop_w + 1 if left + crop_w < width else crop_w - 1
    if crop_h % 2:
        crop_h = crop_h + 1 if top + crop_h < height else crop_h - 1
    crop_w = max(2, crop_w)
    crop_h = max(2, crop_h)
    return ContentCrop(left, top, crop_w, crop_h)


def _cache_path(data_dir: Path, path: Path) -> Path:
    stamp = path.stat()
    name = f"overlay-{stamp.st_size}-{stamp.st_mtime_ns}.json"
    return data_dir / name


def detect_content_crop(ffmpeg: str, path: Path, data_dir: Path | None = None) -> ContentCrop | None:
    if data_dir is not None:
        cached = _cache_path(data_dir, path)
        if cached.is_file():
            raw = json.loads(cached.read_text(encoding="utf-8"))
            return ContentCrop(int(raw["x"]), int(raw["y"]), int(raw["w"]), int(raw["h"]))
    info = probe_media(ffmpeg, path)
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-vf",
        "fps=2",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ClipError("таймаут оверлея") from exc
    if proc.returncode != 0 or not proc.stdout:
        return None
    frame_size = info.width * info.height * 3
    if frame_size <= 0:
        return None
    count = len(proc.stdout) // frame_size
    left, top, right, bottom = info.width, info.height, 0, 0
    found = False
    for index in range(count):
        raw = proc.stdout[index * frame_size : (index + 1) * frame_size]
        frame = np.frombuffer(raw, dtype=np.uint8).reshape((info.height, info.width, 3))
        box = bbox_non_green(frame)
        if box is None:
            continue
        found = True
        x0, y0, x1, y1 = box
        left, top = min(left, x0), min(top, y0)
        right, bottom = max(right, x1), max(bottom, y1)
    if not found:
        return None
    crop = pad_even_crop(left, top, right, bottom, info.width, info.height)
    if data_dir is not None:
        data_dir.mkdir(parents=True, exist_ok=True)
        _cache_path(data_dir, path).write_text(
            json.dumps({"x": crop.x, "y": crop.y, "w": crop.w, "h": crop.h}),
            encoding="utf-8",
        )
    return crop
