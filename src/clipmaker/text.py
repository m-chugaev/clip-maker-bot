ACCESS = "нет доступа"
NEED_URL = "сначала ссылка на VOD"
BAD_URL = "не понял ссылку. нужна twitch.tv/videos/<id>"
BAD_RANGE = "не понял диапазон. пример: 1:23:10-1:24:00 или 8-13"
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
YT_EMPTY = "пустое название"
YT_MISSING = "файла уже нет"
YT_NOT_CONFIGURED = "YouTube не настроен"
YT_CONNECTED = "YouTube подключён"
YT_NO_LOGIN = "входа нет. запусти scripts/youtube_auth.py"
YT_BUSY = "уже грузится"
YT_NEED_TITLE = "напиши название"
HELP = (
    "twitch.tv/videos/<id> 1:23:10-1:24:00\n"
    "без диапазона — моменты, кнопки 1–10\n"
    "8-13 — поиск, это часы\n"
    "3 -10 +20 — подвинуть момент\n"
    "кроп: x y w h\n"
    "/nocam — без вебки\n"
    "+оверлей / -оверлей\n"
    "/youtube — вход"
)


def crop_prompt(channel: str, width: int, height: int, guess: str | None = None) -> str:
    head = f"{channel} {width}×{height}"
    if not guess:
        return f"{head}\nкроп: x y w h"
    return f"{head}\n{guess}"


def crop_saved(channel: str, x: int, y: int, w: int, h: int) -> str:
    return f"кроп {channel}: {x},{y} {w}×{h}"


def error_text(detail: str) -> str:
    return f"ошибка: {detail}"
