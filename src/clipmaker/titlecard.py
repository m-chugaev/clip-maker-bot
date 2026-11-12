from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from clipmaker.errors import ClipError

CANVAS_W = 1080
CANVAS_H = 1920
SEAM_Y = 720
MAX_TEXT_W = 1000
STROKE = 10
TARGET_SIZE = 120
MIN_SIZE = 100
LINE_GAP = 8
PAD = 36


def _width(font: ImageFont.FreeTypeFont, text: str) -> int:
    bbox = font.getbbox(text)
    return bbox[2] - bbox[0]


def _balanced_lines(words: list[str], font_path: Path) -> list[str]:
    if len(words) < 2:
        return [" ".join(words)]
    font = ImageFont.truetype(str(font_path), TARGET_SIZE)
    best: list[str] | None = None
    best_gap: int | None = None
    for index in range(1, len(words)):
        lines = [" ".join(words[:index]), " ".join(words[index:])]
        gap = abs(_width(font, lines[0]) - _width(font, lines[1]))
        if best_gap is None or gap < best_gap:
            best_gap = gap
            best = lines
    return best or [" ".join(words)]


def title_layout(text: str, font_path: Path) -> tuple[int, list[str]]:
    shown = " ".join((text or "").replace("<", " ").replace(">", " ").split()).upper()
    if len(shown.split()) < 3:
        shown = "WHAT JUST HAPPENED"
    words = shown.split()
    for size in range(TARGET_SIZE, MIN_SIZE - 1, -2):
        font = ImageFont.truetype(str(font_path), size)
        if _width(font, shown) <= MAX_TEXT_W:
            return size, [shown]
    lines = _balanced_lines(words, font_path)
    for size in range(TARGET_SIZE, MIN_SIZE - 1, -2):
        font = ImageFont.truetype(str(font_path), size)
        if all(_width(font, line) <= MAX_TEXT_W for line in lines):
            return size, lines
    return MIN_SIZE, lines


def _placements(lines: list[str], font: ImageFont.FreeTypeFont) -> tuple[int, int, int, list[tuple[str, int, int]]]:
    boxes = [font.getbbox(line) for line in lines]
    widths = [box[2] - box[0] for box in boxes]
    heights = [box[3] - box[1] for box in boxes]
    block_w = max(widths)
    block_h = sum(heights) + LINE_GAP * (len(lines) - 1)
    width = max(1, block_w + PAD * 2)
    height = max(1, block_h + PAD * 2)
    cursor = PAD
    placed: list[tuple[str, int, int]] = []
    for line, box, line_w, line_h in zip(lines, boxes, widths, heights):
        x = int(round(PAD + (block_w - line_w) / 2 - box[0]))
        y = int(round(cursor - box[1]))
        placed.append((line, x, y))
        cursor += line_h + LINE_GAP
    return width, height, block_h, placed


def _draw_lines(image: Image.Image, placed: list[tuple[str, int, int]], font: ImageFont.FreeTypeFont, **kwargs) -> None:
    draw = ImageDraw.Draw(image)
    for line, x, y in placed:
        draw.text((x, y), line, font=font, **kwargs)


def render_title_png(text: str, dest: Path, font_path: Path) -> None:
    if not font_path.is_file():
        raise ClipError("Нет шрифта Bangers 🔤")
    try:
        size, lines = title_layout(text, font_path)
        font = ImageFont.truetype(str(font_path), size)
    except OSError as exc:
        raise ClipError("Нет шрифта Bangers 🔤") from exc
    width, height, block_h, placed = _placements(lines, font)
    mask = Image.new("L", (width, height), 0)
    _draw_lines(mask, placed, font, fill=255)
    column = Image.new("RGBA", (1, height))
    pixels = column.load()
    for y in range(height):
        blend = y / max(1, height - 1)
        red = 255
        green = int(round(225 + (106 - 225) * blend))
        blue = int(round(60 * (1 - blend)))
        pixels[0, y] = (red, green, blue, 255)
    gradient = column.resize((width, height), Image.Resampling.BILINEAR)
    colored = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    colored.paste(gradient, (0, 0), mask)
    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    _draw_lines(
        glow,
        placed,
        font,
        fill=(255, 24, 32, 255),
        stroke_width=18,
        stroke_fill=(255, 24, 32, 255),
    )
    glow = glow.filter(ImageFilter.GaussianBlur(6))
    shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    _draw_lines(
        shadow,
        [(line, x + 4, y + 5) for line, x, y in placed],
        font,
        fill=(0, 0, 0, 130),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(2))
    stroke = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    _draw_lines(stroke, placed, font, fill=(0, 0, 0, 255), stroke_width=STROKE, stroke_fill=(0, 0, 0, 255))
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    layer.alpha_composite(glow)
    layer.alpha_composite(shadow)
    layer.alpha_composite(stroke)
    layer.alpha_composite(colored)
    canvas = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    center_y = PAD + block_h / 2
    paste_x = int(round((CANVAS_W - width) / 2))
    paste_y = int(round(SEAM_Y - center_y))
    _composite(canvas, layer, paste_x, paste_y)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest, "TIFF")  # bundled ffmpeg has no PNG decoder (no zlib)


def _composite(canvas: Image.Image, layer: Image.Image, x: int, y: int) -> None:
    src_x = max(0, -x)
    src_y = max(0, -y)
    dest_x = max(0, x)
    dest_y = max(0, y)
    if src_x >= layer.width or src_y >= layer.height or dest_x >= canvas.width or dest_y >= canvas.height:
        return
    cropped = layer.crop((src_x, src_y, layer.width, layer.height))
    canvas.alpha_composite(cropped, (dest_x, dest_y))
