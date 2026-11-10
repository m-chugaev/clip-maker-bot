ACCESS = "нет доступа"
NEED_URL = "сначала ссылка на VOD"
BAD_URL = "не понял ссылку. нужна twitch.tv/videos/<id>"
BAD_RANGE = "не понял диапазон. пример: 1:23:10-1:24:00"
BAD_CROP = "не понял кроп. пример: 0 314 397 223"
NO_ACTIVE = "нет активного запроса"
CANCELLED = "отменено"
STALE = "кнопка устарела"
NO_PEAKS = "нет явных пиков. пришли диапазон"
PRESETS_EMPTY = "пресетов нет"
OVERLAY_ON = "оверлей включён"
OVERLAY_OFF = "оверлей выключен"
PICK = "выбери момент"
NONE_SELECTED = "ничего не выбрано"
NO_MORE = "больше нет"
BAD_MOMENT = "нет такого номера"
HELP = (
    "twitch.tv/videos/<id> 1:23:10-1:24:00\n"
    "без диапазона — моменты, кнопки 1–10\n"
    "3 -10 +20 — подвинуть момент\n"
    "кроп: x y w h\n"
    "/nocam — без вебки\n"
    "+оверлей / -оверлей"
)


def crop_prompt(channel: str, width: int, height: int, guess: str | None = None) -> str:
    head = f"{channel} {width}×{height}"
    if not guess:
        return f"{head}\nкроп: x y w h"
    return f"{head}\n{guess}"


def crop_saved(channel: str, x: int, y: int, w: int, h: int) -> str:
    return f"кроп {channel}: {x},{y} {w}×{h}"


def too_long_vod(hours: int) -> str:
    return f"VOD длиннее {hours} ч. пришли диапазон"


def error_text(detail: str) -> str:
    return f"ошибка: {detail}"
