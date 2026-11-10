from __future__ import annotations

import subprocess

from clipmaker.errors import ClipError

LOUDNESS_FILTER = (
    "aresample=8000,asetnsamples=n=8000:p=0,"
    "astats=metadata=1:reset=1:length=1,"
    "ametadata=print:key=lavfi.astats.Overall.RMS_level"
)


def loudness_command(ffmpeg: str, source: str) -> list[str]:
    return [
        ffmpeg,
        "-hide_banner",
        "-i",
        source,
        "-af",
        LOUDNESS_FILTER,
        "-f",
        "null",
        "-",
    ]


def parse_astats(text: str) -> tuple[list[float], list[float]]:
    times: list[float] = []
    levels: list[float] = []
    pending: float | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if "pts_time:" in line:
            token = line.split("pts_time:", 1)[1].strip().split()[0]
            try:
                pending = float(token)
            except ValueError:
                pending = None
            continue
        if "RMS_level=" not in line or pending is None:
            continue
        token = line.split("RMS_level=", 1)[1].strip().split()[0]
        if token in {"-inf", "inf", "nan"}:
            value = -120.0
        else:
            try:
                value = float(token)
            except ValueError:
                continue
        times.append(pending)
        levels.append(value)
        pending = None
    return times, levels


def measure_loudness(ffmpeg: str, source: str, timeout: float = 3600) -> tuple[list[float], list[float]]:
    cmd = loudness_command(ffmpeg, source)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ClipError("таймаут громкости") from exc
    if proc.returncode != 0:
        raise ClipError("не посчитал громкость")
    return parse_astats(proc.stderr)
