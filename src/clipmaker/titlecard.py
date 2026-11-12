from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from clipmaker.errors import ClipError

CANVAS_W = 1080
CANVAS_H = 1920
SEAM_Y = 720
MAX_TEXT_W = 1000
STROKE = 10


def _fit_font(text: str, font_path: Path) -> tuple[ImageFont.FreeTypeFont, tuple[int, int, int, int]]:
    size = 120
    font = ImageFont.truetype(str(font_path), size)
    bbox = font.getbbox(text)
    while size > 36 and bbox[2] - bbox[0] > MAX_TEXT_W:
        size -= 2
        font = ImageFont.truetype(str(font_path), size)
        bbox = font.getbbox(text)
    return font, bbox


def render_title_png(text: str, dest: Path, font_path: Path) -> None:
    shown = " ".join((text or "").replace("<", " ").replace(">", " ").split()).upper()
    if len(shown.split()) < 3:
        shown = "WHAT JUST HAPPENED"
    if not font_path.is_file():
        raise ClipError("Нет шрифта Bangers 🔤")
    try:
        font, bbox = _fit_font(shown, font_path)
    except OSError as exc:
        raise ClipError("Нет шрифта Bangers 🔤") from exc
    pad = 36
    width = max(1, bbox[2] - bbox[0] + pad * 2)
    height = max(1, bbox[3] - bbox[1] + pad * 2)
    origin = (pad - bbox[0], pad - bbox[1])
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).text(origin, shown, font=font, fill=255)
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
    ImageDraw.Draw(glow).text(
        origin,
        shown,
        font=font,
        fill=(255, 24, 32, 255),
        stroke_width=18,
        stroke_fill=(255, 24, 32, 255),
    )
    glow = glow.filter(ImageFilter.GaussianBlur(6))
    shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).text((origin[0] + 4, origin[1] + 5), shown, font=font, fill=(0, 0, 0, 130))
    shadow = shadow.filter(ImageFilter.GaussianBlur(2))
    stroke = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ImageDraw.Draw(stroke).text(origin, shown, font=font, fill=(0, 0, 0, 255), stroke_width=STROKE, stroke_fill=(0, 0, 0, 255))
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    layer.alpha_composite(glow)
    layer.alpha_composite(shadow)
    layer.alpha_composite(stroke)
    layer.alpha_composite(colored)
    canvas = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    center_y = pad + (bbox[3] - bbox[1]) / 2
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
